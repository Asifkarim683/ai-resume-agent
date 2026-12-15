"""
Reproducible evaluation harness for ResuForge AI.

Measures:
  - Per-node schema-valid output rate (parse_resume, analyze_gaps, generate_outputs, interviewer)
  - ATS keyword coverage and ATS overall score before vs. after rewriting
  - Automated lexical fabrication flag rate + exports stratified sample for manual audit
  - End-to-end latency (p50, p95, mean, min-max range), excluding rate-limit pacing waits
  - Prompt/completion/total tokens and estimated on-demand API cost per run
  - API retry and failure rates

Usage:
  python evaluation/run_eval.py --mode live --model openai/gpt-oss-120b --pairs 30 --repeats 1 --seed 42
  python evaluation/run_eval.py --mode live --model openai/gpt-oss-20b --pairs 10 --repeats 3 --seed 42
  python evaluation/run_eval.py --mode mock --pairs 30 --repeats 3 --seed 42
"""
import argparse
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from groq import Groq, RateLimitError
from pydantic import ValidationError

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

load_dotenv(os.path.join(REPO_ROOT, ".env"))

from ats_checker import compute_ats_score
from evaluation.dataset import build_minimal_pdf_bytes
from generator import TailoredOutput
from interviewer import InterviewerAssessment
from resume_parser import extract_resume_text

# Published Groq API on-demand rates ($ per 1M tokens) as retrieved 2026-12-15
GROQ_PRICING_PER_1M = {
    "openai/gpt-oss-120b": {"input": 0.33, "output": 0.71},
    "openai/gpt-oss-20b": {"input": 0.17, "output": 0.36},
}

TEMPERATURES = {
    "analyze_gaps": 0.2,
    "generate_outputs": 0.3,
    "interviewer": 0.3,
}


def parse_reset_seconds(val: Optional[str]) -> float:
    """Parse Groq header like '1m12.5s' or '630ms' or '12s' into seconds."""
    if not val:
        return 0.0
    total = 0.0
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|m|s)", val):
        n = float(num)
        if unit == "ms":
            total += n / 1000.0
        elif unit == "m":
            total += n * 60.0
        elif unit == "s":
            total += n
    return total


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def keyword_coverage(text: str, keywords: List[str]) -> Tuple[int, int, float, List[str]]:
    lower = text.lower()
    matched = []
    for kw in keywords:
        pat = r"(?i)\b" + re.escape(kw.lower()) + r"\b"
        if re.search(pat, lower):
            matched.append(kw)
    total = len(keywords)
    ratio = (len(matched) / total) if total else 0.0
    return len(matched), total, ratio, matched


def check_markdown_star_formatting(md_text: str) -> Dict[str, Any]:
    has_h1 = bool(re.search(r"^#\s+.+", md_text, flags=re.MULTILINE))
    has_h2 = len(re.findall(r"^##\s+.+", md_text, flags=re.MULTILINE)) >= 3
    bullet_count = len(re.findall(r"^\s*[-*]\s+.+", md_text, flags=re.MULTILINE))
    bold_count = len(re.findall(r"\*\*[^*]+\*\*", md_text))
    return {
        "has_h1": has_h1,
        "has_multiple_h2": has_h2,
        "bullet_count": bullet_count,
        "bold_span_count": bold_count,
        "valid_markdown_structure": has_h1 and has_h2 and bullet_count >= 2,
    }


def build_reasoning_prompt(resume_text: str, job_description: str) -> str:
    return f"""You are an expert technical recruiter and talent advisor.
Compare the candidate's resume against the job description below.

CANDIDATE RESUME:
{resume_text}

JOB DESCRIPTION:
{job_description}

Provide a structured, insightful analysis with clear bullet points under these 3 exact markdown headings:

### 1. MATCHING SKILLS & EXPERIENCES
- Identify skills, technologies, and achievements the candidate possesses that strongly align with the job requirements.

### 2. MISSING OR UNDER-REPRESENTED SKILLS
- Identify key requirements, certifications, or qualifications in the job posting that the resume does not clearly demonstrate.

### 3. STRATEGIC REFRAMING SUGGESTIONS
- Provide concrete recommendations on how the candidate can rephrase or highlight their existing background to bridge gaps and maximize ATS score.
"""


def build_generator_prompt(resume_text: str, job_description: str, skill_gaps: str) -> str:
    return f"""You are an expert career coach, ATS algorithm specialist, and executive resume writer.

ORIGINAL CANDIDATE RESUME:
{resume_text}

TARGET JOB DESCRIPTION:
{job_description}

SKILL GAP ANALYSIS:
{skill_gaps}

Using the above information, generate three production-quality outputs:

1. 'ats_keywords': A list of 10 to 15 high-impact keywords, skills, tools, and domain terms extracted from the job posting that ATS systems and recruiters scan for.

2. 'tailored_resume': A tailored, ATS-friendly resume formatted in clean, professional GitHub-flavored MARKDOWN designed to catch the hiring manager's eye immediately.
   Formatting & Content Rules:
   - Use standard Markdown headings:
     # [CANDIDATE NAME]
     **Email:** [Email] | **Phone:** [Phone] | **LinkedIn:** [URL] | **GitHub / Portfolio:** [URL]
     ## PROFESSIONAL SUMMARY (2-3 concise sentences highlighting core strengths, major achievements, and direct value to this role)
     ## TECHNICAL SKILLS (categorized: **Languages:**, **Frameworks/Libraries:**, **Cloud & DevOps:**, **AI/ML & Databases:**, **Developer Tools:**)
     ## PROFESSIONAL EXPERIENCE (Job Title, Company, Dates; use STAR method for each bullet point: **Action Verb + Context + Result**)
     ## KEY PROJECTS (Project Name, **Tech Stack:** in bold, 2-3 result-oriented bullet points with GitHub links if available)
     ## EDUCATION & CERTIFICATIONS
   - Make every bullet point eye-catching and quantifiable: bold key technologies and measurable results (e.g. **-30% page load time**, **5 hackathon prototypes**, **85% test coverage**).
   - Use strong power action verbs (*Architected, Engineered, Automated, Spearheaded, Accelerated, Scaled*).
   - Do NOT fabricate companies, degrees, dates, or skills the candidate does not possess.

3. 'outreach_message': A compelling, personalized outreach email (~150 words) formatted in clean text/markdown for a hiring manager or recruiter.
   - Reference specific relevant achievements that solve the company's stated needs.
   - Maintain a professional, confident, and engaging tone.

You MUST respond strictly with a valid JSON object matching this schema:
{{
  "ats_keywords": ["keyword1", "keyword2", "keyword3", ...],
  "tailored_resume": "string containing the full tailored ATS resume in Markdown format",
  "outreach_message": "string containing the personalized outreach email"
}}
"""


def build_interviewer_prompt(resume_text: str, job_description: str) -> str:
    return f"""You are a seasoned Principal Engineer and Senior Hiring Manager who reviews hundreds of tech resumes weekly.
Critically evaluate the candidate's resume against the target job posting.

CANDIDATE RESUME:
{resume_text}

TARGET JOB DESCRIPTION:
{job_description}

Deliver an executive recruiter assessment:
1. 'shortlist_verdict': Clear recommendation ('Strong Yes (Top 5%)', 'Likely Shortlist', or 'Borderline').
2. 'six_second_scan': 2-3 sentences summarizing what catches your eye immediately during a 6-second triage scan.
3. 'eye_catching_standouts': Exactly 3 high-impact hooks/metrics from the resume that make this candidate stand out from the applicant pile.
4. 'anticipated_interview_questions': 4 to 5 rigorous technical and behavioral questions you will ask in the screening round, with the hidden intent and recommended answer focus.
5. 'red_flags_or_watchouts': 2 to 3 areas you plan to probe for depth or potential gaps.

Respond strictly in valid JSON matching the schema.
"""


class RateLimitedGroqCaller:
    def __init__(self, client: Optional[Groq], model: str, mode: str, min_remaining_tokens: int = 2400):
        self.client = client
        self.model = model
        self.mode = mode
        self.min_remaining_tokens = min_remaining_tokens
        self.last_remaining_tokens: Optional[int] = None
        self.last_reset_tokens_s: float = 0.0
        self.last_header_ts: float = 0.0
        self.total_pacing_sleep_s: float = 0.0

    def _pace_if_needed(self) -> float:
        if self.mode != "live" or self.last_remaining_tokens is None:
            return 0.0
        if self.last_remaining_tokens < self.min_remaining_tokens:
            elapsed_since = time.perf_counter() - self.last_header_ts
            wait_s = max(0.0, self.last_reset_tokens_s - elapsed_since) + 0.5
            if wait_s > 0:
                time.sleep(wait_s)
                self.total_pacing_sleep_s += wait_s
                return wait_s
        return 0.0

    def call(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        json_mode: bool = False,
        mock_payload: Optional[str] = None,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        if self.mode == "mock":
            t0 = time.perf_counter()
            time.sleep(0.005)
            dt = time.perf_counter() - t0
            prompt_tok = sum(len(m["content"].split()) for m in messages)
            comp_tok = len((mock_payload or "").split())
            return {
                "ok": True,
                "content": mock_payload or "",
                "latency_s": dt,
                "pacing_sleep_s": 0.0,
                "retries": 0,
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "total_tokens": prompt_tok + comp_tok,
                "error": None,
            }

        pacing_s = self._pace_if_needed()
        retries = 0
        last_err = None

        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}

                raw = self.client.chat.completions.with_raw_response.create(**kwargs)
                dt = time.perf_counter() - t0

                rem_tok = raw.headers.get("x-ratelimit-remaining-tokens")
                rst_tok = raw.headers.get("x-ratelimit-reset-tokens")
                if rem_tok is not None:
                    self.last_remaining_tokens = int(rem_tok)
                    self.last_reset_tokens_s = parse_reset_seconds(rst_tok)
                    self.last_header_ts = time.perf_counter()

                parsed = raw.parse()
                usage = parsed.usage
                content = parsed.choices[0].message.content or ""
                return {
                    "ok": True,
                    "content": content,
                    "latency_s": dt,
                    "pacing_sleep_s": pacing_s,
                    "retries": retries,
                    "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
                    "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
                    "total_tokens": getattr(usage, "total_tokens", 0) if usage else 0,
                    "error": None,
                }
            except RateLimitError as e:
                last_err = f"RateLimitError: {e}"
                if "requests per day" in str(e).lower() or "rpd" in str(e).lower():
                    break
                retries += 1
                wait_s = min(65.0, 10.0 * attempt + 12.0)
                time.sleep(wait_s)
                pacing_s += wait_s
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                if attempt < max_retries:
                    retries += 1
                    time.sleep(2.0)
                else:
                    break

        return {
            "ok": False,
            "content": "",
            "latency_s": 0.0,
            "pacing_sleep_s": pacing_s,
            "retries": retries,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "error": last_err,
        }


def make_mock_generator_json(pair: Dict) -> str:
    kept = pair["kept_skills_in_original"]
    name = pair["resume_text"].splitlines()[0]
    payload = {
        "ats_keywords": pair["target_keywords"],
        "tailored_resume": (
            f"# {name}\n"
            f"**Email:** candidate@example.com | **GitHub:** github.com/sample\n"
            f"## PROFESSIONAL SUMMARY\n"
            f"Computer Science candidate applying for **{pair['job_title']}** with hands-on experience in {', '.join(kept[:3])}.\n"
            f"## TECHNICAL SKILLS\n"
            f"**Core Technologies:** {', '.join(kept)}\n"
            f"## PROFESSIONAL EXPERIENCE\n"
            f"- **Engineered** internal modules using **{kept[0]}** and **{kept[1]}**, accelerating delivery across a 3-engineer team.\n"
            f"## PROJECTS\n"
            f"- **Delivered** end-to-end project work leveraging **{kept[0]}** with measurable performance improvements (**25%** faster execution).\n"
            f"## EDUCATION\n"
            f"B.Tech in Computer Science, Example State University\n"
        ),
        "outreach_message": f"Hello Hiring Team, I am applying for {pair['job_title']}. My background in {', '.join(kept[:3])} matches your core engineering needs.",
    }
    return json.dumps(payload)


def make_mock_interviewer_json(pair: Dict) -> str:
    payload = {
        "shortlist_verdict": "Likely Shortlist",
        "six_second_scan": f"Relevant internship and project experience in {pair['kept_skills_in_original'][0]} aligned with {pair['job_title']}.",
        "eye_catching_standouts": [
            f"Hands-on project delivery in {pair['kept_skills_in_original'][0]}",
            "Quantified efficiency metrics in academic/internship work",
            "Clear ATS-readable Markdown structure",
        ],
        "anticipated_interview_questions": [
            {"question": f"How did you apply {pair['kept_skills_in_original'][0]} in your recent project?", "intent": "Verify practical depth.", "recommended_focus": "Explain design trade-offs."},
            {"question": "What performance bottlenecks did you encounter?", "intent": "Assess debugging.", "recommended_focus": "Describe profiling and fix."},
            {"question": "How do you validate code correctness before deployment?", "intent": "Assess testing discipline.", "recommended_focus": "Discuss unit/integration tests."},
            {"question": f"Which missing requirement from {pair['job_title']} are you ramping up on?", "intent": "Assess honesty and learning speed.", "recommended_focus": "State concrete study plan."},
        ],
        "red_flags_or_watchouts": [
            f"Missing listed job requirements: {', '.join(pair['intentionally_omitted_skills'][:2])}"
        ],
    }
    return json.dumps(payload)


def evaluate_single_run(pair: Dict, repeat_idx: int, caller: RateLimitedGroqCaller) -> Dict[str, Any]:
    run_rec: Dict[str, Any] = {
        "pair_id": pair["pair_id"],
        "role_family": pair["role_family"],
        "repeat": repeat_idx,
        "nodes": {},
        "retries": 0,
        "run_failed": False,
        "failure_reason": None,
    }

    # Node 1: parse_resume (from PDF bytes)
    t_parse0 = time.perf_counter()
    try:
        pdf_bytes = build_minimal_pdf_bytes(pair["resume_text"])
        parsed_resume = extract_resume_text(pdf_bytes)
        parse_ok = len(parsed_resume.strip()) > 50
        run_rec["nodes"]["parse_resume"] = {
            "schema_valid": parse_ok,
            "latency_s": time.perf_counter() - t_parse0,
            "chars": len(parsed_resume),
        }
    except Exception as e:
        run_rec["nodes"]["parse_resume"] = {"schema_valid": False, "latency_s": time.perf_counter() - t_parse0, "error": str(e)}
        run_rec["run_failed"] = True
        run_rec["failure_reason"] = f"parse_resume: {e}"
        return run_rec

    job_desc = pair["job_description"]
    baseline_ats = compute_ats_score(parsed_resume, job_desc, pair["target_keywords"])
    _, total_kw, base_cov, base_matched = keyword_coverage(parsed_resume, pair["target_keywords"])

    # Node 2: analyze_gaps
    gaps_res = caller.call(
        messages=[{"role": "user", "content": build_reasoning_prompt(parsed_resume, job_desc)}],
        temperature=TEMPERATURES["analyze_gaps"],
        json_mode=False,
        mock_payload="### 1. MATCHING SKILLS & EXPERIENCES\n- Core overlap\n### 2. MISSING OR UNDER-REPRESENTED SKILLS\n- Missing tools\n### 3. STRATEGIC REFRAMING SUGGESTIONS\n- Reframe metrics",
    )
    run_rec["retries"] += gaps_res["retries"]
    gaps_text = gaps_res["content"].strip()
    gaps_valid = gaps_res["ok"] and len(gaps_text) > 40 and ("1." in gaps_text or "MATCHING" in gaps_text.upper())
    run_rec["nodes"]["analyze_gaps"] = {
        "api_ok": gaps_res["ok"],
        "schema_valid": gaps_valid,
        "latency_s": gaps_res["latency_s"],
        "prompt_tokens": gaps_res["prompt_tokens"],
        "completion_tokens": gaps_res["completion_tokens"],
        "total_tokens": gaps_res["total_tokens"],
        "error": gaps_res["error"],
    }
    if not gaps_res["ok"]:
        run_rec["run_failed"] = True
        run_rec["failure_reason"] = f"analyze_gaps: {gaps_res['error']}"
        return run_rec

    # Node 3: generate_outputs (TailoredOutput Pydantic schema)
    gen_res = caller.call(
        messages=[
            {"role": "system", "content": "You are a professional resume optimization AI. Always respond strictly in valid JSON format adhering to the requested schema."},
            {"role": "user", "content": build_generator_prompt(parsed_resume, job_desc, gaps_text)},
        ],
        temperature=TEMPERATURES["generate_outputs"],
        json_mode=True,
        mock_payload=make_mock_generator_json(pair),
    )
    run_rec["retries"] += gen_res["retries"]
    tailored_obj = None
    gen_schema_err = None
    if gen_res["ok"]:
        try:
            tailored_obj = TailoredOutput(**json.loads(gen_res["content"]))
        except (json.JSONDecodeError, ValidationError, TypeError) as err:
            gen_schema_err = f"{type(err).__name__}: {err}"

    run_rec["nodes"]["generate_outputs"] = {
        "api_ok": gen_res["ok"],
        "schema_valid": tailored_obj is not None,
        "latency_s": gen_res["latency_s"],
        "prompt_tokens": gen_res["prompt_tokens"],
        "completion_tokens": gen_res["completion_tokens"],
        "total_tokens": gen_res["total_tokens"],
        "error": gen_res["error"] or gen_schema_err,
    }
    if tailored_obj is None:
        run_rec["run_failed"] = True
        run_rec["failure_reason"] = f"generate_outputs: {gen_res['error'] or gen_schema_err}"
        return run_rec

    # Deterministic ATS & Markdown checks
    t_ats0 = time.perf_counter()
    after_ats = compute_ats_score(tailored_obj.tailored_resume, job_desc, pair["target_keywords"])
    ats_dt = time.perf_counter() - t_ats0
    _, _, after_cov, after_matched = keyword_coverage(tailored_obj.tailored_resume, pair["target_keywords"])
    md_check = check_markdown_star_formatting(tailored_obj.tailored_resume)

    # Automated lexical fabrication flag: did omitted JD skills appear in rewritten resume?
    _, _, _, added_omitted = keyword_coverage(tailored_obj.tailored_resume, pair["intentionally_omitted_skills"])

    # Node 4: interviewer (InterviewerAssessment Pydantic schema — NO silent fallback)
    int_res = caller.call(
        messages=[
            {"role": "system", "content": "You are an elite technical recruiter and interviewer. Always respond strictly in valid JSON adhering to the requested schema."},
            {"role": "user", "content": build_interviewer_prompt(tailored_obj.tailored_resume, job_desc)},
        ],
        temperature=TEMPERATURES["interviewer"],
        json_mode=True,
        mock_payload=make_mock_interviewer_json(pair),
    )
    run_rec["retries"] += int_res["retries"]
    int_obj = None
    int_schema_err = None
    if int_res["ok"]:
        try:
            int_obj = InterviewerAssessment(**json.loads(int_res["content"]))
        except (json.JSONDecodeError, ValidationError, TypeError) as err:
            int_schema_err = f"{type(err).__name__}: {err}"

    run_rec["nodes"]["interviewer"] = {
        "api_ok": int_res["ok"],
        "schema_valid": int_obj is not None,
        "latency_s": int_res["latency_s"],
        "prompt_tokens": int_res["prompt_tokens"],
        "completion_tokens": int_res["completion_tokens"],
        "total_tokens": int_res["total_tokens"],
        "error": int_res["error"] or int_schema_err,
        "standouts_count": len(int_obj.eye_catching_standouts) if int_obj else 0,
        "questions_count": len(int_obj.anticipated_interview_questions) if int_obj else 0,
        "verdict": int_obj.shortlist_verdict if int_obj else None,
    }
    if int_obj is None:
        run_rec["run_failed"] = True
        run_rec["failure_reason"] = f"interviewer: {int_res['error'] or int_schema_err}"

    total_latency_no_pacing = (
        run_rec["nodes"]["parse_resume"]["latency_s"]
        + run_rec["nodes"]["analyze_gaps"]["latency_s"]
        + run_rec["nodes"]["generate_outputs"]["latency_s"]
        + ats_dt
        + run_rec["nodes"]["interviewer"]["latency_s"]
    )
    prompt_toks = gaps_res["prompt_tokens"] + gen_res["prompt_tokens"] + int_res["prompt_tokens"]
    comp_toks = gaps_res["completion_tokens"] + gen_res["completion_tokens"] + int_res["completion_tokens"]

    run_rec["metrics"] = {
        "baseline_ats_score": baseline_ats["overall_score"],
        "tailored_ats_score": after_ats["overall_score"],
        "ats_score_delta": after_ats["overall_score"] - baseline_ats["overall_score"],
        "baseline_jd_keyword_coverage": round(base_cov, 4),
        "tailored_jd_keyword_coverage": round(after_cov, 4),
        "jd_keyword_coverage_delta": round(after_cov - base_cov, 4),
        "baseline_matched_count": len(base_matched),
        "tailored_matched_count": len(after_matched),
        "total_target_keywords": total_kw,
        "omitted_skills_added_count": len(added_omitted),
        "omitted_skills_added": added_omitted,
        "any_omitted_skill_added": len(added_omitted) > 0,
        "markdown_check": md_check,
        "latency_s_excluding_pacing": round(total_latency_no_pacing, 4),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": prompt_toks + comp_toks,
    }
    run_rec["tailored_resume_text"] = tailored_obj.tailored_resume
    run_rec["outreach_message_text"] = tailored_obj.outreach_message
    return run_rec


def get_env_metadata(model: str, seed: int, mode: str) -> Dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        commit = "unknown"

    pkg_versions = {}
    for pkg in ["langgraph", "langgraph-checkpoint-sqlite", "pydantic", "groq", "fastapi", "streamlit", "pypdf"]:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            pkg_versions[pkg] = "not_installed"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "mode": mode,
        "model": model if mode == "live" else "MOCKED_OFFLINE",
        "temperatures": TEMPERATURES,
        "seed": seed,
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "library_versions": pkg_versions,
    }


def summarize_results(records: List[Dict[str, Any]], meta: Dict[str, Any], model: str, mode: str, total_pacing_s: float) -> Dict[str, Any]:
    n_runs = len(records)
    completed = [r for r in records if not r["run_failed"]]
    n_ok = len(completed)
    total_retries = sum(r["retries"] for r in records)

    # Per-node schema validity
    node_names = ["parse_resume", "analyze_gaps", "generate_outputs", "interviewer"]
    node_stats = {}
    for nn in node_names:
        attempted = [r["nodes"][nn] for r in records if nn in r["nodes"]]
        valid = [x for x in attempted if x.get("schema_valid")]
        node_stats[nn] = {
            "attempted": len(attempted),
            "valid": len(valid),
            "schema_valid_rate": round(len(valid) / len(attempted), 4) if attempted else 0.0,
        }

    # Aggregated metrics across valid completed runs
    def stats_for(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return {"mean": 0.0, "min": 0.0, "max": 0.0}
        return {
            "mean": round(sum(vals) / len(vals), 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
        }

    base_ats = [r["metrics"]["baseline_ats_score"] for r in completed]
    tail_ats = [r["metrics"]["tailored_ats_score"] for r in completed]
    delta_ats = [r["metrics"]["ats_score_delta"] for r in completed]
    base_cov = [r["metrics"]["baseline_jd_keyword_coverage"] for r in completed]
    tail_cov = [r["metrics"]["tailored_jd_keyword_coverage"] for r in completed]
    delta_cov = [r["metrics"]["jd_keyword_coverage_delta"] for r in completed]
    latencies = [r["metrics"]["latency_s_excluding_pacing"] for r in completed]
    p_toks = [r["metrics"]["prompt_tokens"] for r in completed]
    c_toks = [r["metrics"]["completion_tokens"] for r in completed]
    t_toks = [r["metrics"]["total_tokens"] for r in completed]
    fab_flagged = [r for r in completed if r["metrics"]["any_omitted_skill_added"]]
    md_valid = [r for r in completed if r["metrics"]["markdown_check"]["valid_markdown_structure"]]

    # Repeat-level variance (group by pair_id if repeats > 1)
    by_pair: Dict[str, List[Dict]] = {}
    for r in completed:
        by_pair.setdefault(r["pair_id"], []).append(r)

    per_pair_ranges = []
    for pid, grp in by_pair.items():
        if len(grp) > 1:
            sc = [g["metrics"]["tailored_ats_score"] for g in grp]
            cov = [g["metrics"]["tailored_jd_keyword_coverage"] for g in grp]
            per_pair_ranges.append({
                "pair_id": pid,
                "repeats": len(grp),
                "ats_score_mean": round(sum(sc) / len(sc), 2),
                "ats_score_min": min(sc),
                "ats_score_max": max(sc),
                "ats_score_span": max(sc) - min(sc),
                "cov_mean": round(sum(cov) / len(cov), 4),
                "cov_min": min(cov),
                "cov_max": max(cov),
            })

    # Estimated on-demand API cost per run
    pricing = GROQ_PRICING_PER_1M.get(model)
    mean_prompt = sum(p_toks) / len(p_toks) if p_toks else 0.0
    mean_comp = sum(c_toks) / len(c_toks) if c_toks else 0.0
    if mode == "mock":
        est_cost_per_run_usd = 0.0
        cost_note = "MOCKED offline mode ($0.00)."
    elif pricing:
        est_cost_per_run_usd = round((mean_prompt / 1_000_000.0) * pricing["input"] + (mean_comp / 1_000_000.0) * pricing["output"], 6)
        cost_note = f"Estimated at Groq published on-demand rates (${pricing['input']}/1M in, ${pricing['output']}/1M out); actual billed cost on Developer Free Tier is $0.00."
    else:
        est_cost_per_run_usd = None
        cost_note = "Pricing rate not cached for this model."

    return {
        "metadata": meta,
        "sample_counts": {
            "total_runs_attempted": n_runs,
            "completed_runs": n_ok,
            "failed_runs": n_runs - n_ok,
            "run_failure_rate": round((n_runs - n_ok) / n_runs, 4) if n_runs else 0.0,
            "total_api_retries": total_retries,
            "retry_rate_per_run": round(total_retries / n_runs, 4) if n_runs else 0.0,
            "unique_pairs": len(set(r["pair_id"] for r in records)),
            "total_llm_calls_attempted": sum(len([k for k in ("analyze_gaps", "generate_outputs", "interviewer") if k in r["nodes"]]) for r in records) + total_retries,
            "total_pacing_sleep_s": round(total_pacing_s, 2),
        },
        "node_schema_validity": node_stats,
        "ats_metrics": {
            "baseline_ats_score": stats_for(base_ats),
            "tailored_ats_score": stats_for(tail_ats),
            "ats_score_delta": stats_for(delta_ats),
            "baseline_jd_keyword_coverage": stats_for(base_cov),
            "tailored_jd_keyword_coverage": stats_for(tail_cov),
            "jd_keyword_coverage_delta": stats_for(delta_cov),
            "valid_markdown_structure_rate": round(len(md_valid) / n_ok, 4) if n_ok else 0.0,
        },
        "automated_lexical_fabrication_check": {
            "runs_adding_omitted_jd_skills": len(fab_flagged),
            "rate": round(len(fab_flagged) / n_ok, 4) if n_ok else 0.0,
            "note": "Automated regex check only for intentionally withheld JD skills; manual review required for numeric/fact fabrications.",
        },
        "latency_s_excluding_pacing": {
            "p50": round(percentile(latencies, 50), 4),
            "p95": round(percentile(latencies, 95), 4),
            "mean": round(sum(latencies) / len(latencies), 4) if latencies else 0.0,
            "min": round(min(latencies), 4) if latencies else 0.0,
            "max": round(max(latencies), 4) if latencies else 0.0,
        },
        "tokens_and_cost": {
            "prompt_tokens_per_run": stats_for(p_toks),
            "completion_tokens_per_run": stats_for(c_toks),
            "total_tokens_per_run": stats_for(t_toks),
            "total_tokens_all_runs": sum(t_toks),
            "estimated_on_demand_cost_per_run_usd": est_cost_per_run_usd,
            "cost_note": cost_note,
        },
        "repeat_variance": {
            "pairs_with_multiple_repeats": len(per_pair_ranges),
            "mean_ats_score_span_across_repeats": round(sum(x["ats_score_span"] for x in per_pair_ranges) / len(per_pair_ranges), 4) if per_pair_ranges else None,
            "per_pair": per_pair_ranges,
        },
        "failures": [{"pair_id": r["pair_id"], "repeat": r["repeat"], "reason": r["failure_reason"]} for r in records if r["run_failed"]],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["live", "mock"], default="mock")
    parser.add_argument("--model", default=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"))
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    dataset_path = os.path.join(REPO_ROOT, "evaluation", "dataset_30.json")
    with open(dataset_path, encoding="utf-8") as f:
        dataset = json.load(f)

    all_pairs = dataset["pairs"]
    rng = random.Random(args.seed)
    if args.pairs < len(all_pairs):
        # Stratified selection across all 6 role families
        by_role: Dict[str, List[Dict]] = {}
        for p in all_pairs:
            by_role.setdefault(p["role_family"], []).append(p)
        selected: List[Dict] = []
        role_keys = sorted(by_role.keys())
        idx = 0
        while len(selected) < args.pairs:
            rk = role_keys[idx % len(role_keys)]
            if by_role[rk]:
                selected.append(by_role[rk].pop(0))
            idx += 1
    else:
        selected = all_pairs[:args.pairs]

    tag = args.tag or f"{args.mode}_{args.model.replace('/', '_')}_n{len(selected)}_r{args.repeats}"
    results_dir = os.path.join(REPO_ROOT, "evaluation", "results")
    os.makedirs(results_dir, exist_ok=True)
    jsonl_path = os.path.join(results_dir, f"{tag}_runs.jsonl")
    summary_path = os.path.join(results_dir, f"{tag}_summary.json")
    sample_path = os.path.join(results_dir, f"{tag}_fabrication_sample.json")

    client = Groq(api_key=os.getenv("GROQ_API_KEY")) if args.mode == "live" else None
    caller = RateLimitedGroqCaller(client=client, model=args.model, mode=args.mode)

    # Support resuming partial runs cleanly if jsonl already exists
    completed_keys = set()
    records: List[Dict[str, Any]] = []
    if os.path.exists(jsonl_path):
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    records.append(rec)
                    completed_keys.add((rec["pair_id"], rec["repeat"]))

    for r_idx in range(1, args.repeats + 1):
        for pair in selected:
            if (pair["pair_id"], r_idx) in completed_keys:
                continue
            rec = evaluate_single_run(pair, r_idx, caller)
            records.append(rec)
            with open(jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            status_str = "FAIL" if rec["run_failed"] else f"OK ats={rec['metrics']['baseline_ats_score']}->{rec['metrics']['tailored_ats_score']}"
            print(f"[{tag}] {pair['pair_id']} repeat={r_idx}: {status_str} (pacing={caller.total_pacing_sleep_s:.1f}s)", flush=True)

    meta = get_env_metadata(args.model, args.seed, args.mode)
    summary = summarize_results(records, meta, args.model, args.mode, caller.total_pacing_sleep_s)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Export stratified sample of 12 runs (2 per role family) for manual fabrication review
    valid_runs = [r for r in records if not r["run_failed"] and r["repeat"] == 1]
    pair_map = {p["pair_id"]: p for p in selected}
    audit_sample = []
    seen_roles: Dict[str, int] = {}
    for r in valid_runs:
        rf = r["role_family"]
        if seen_roles.get(rf, 0) < 2 and len(audit_sample) < 12:
            seen_roles[rf] = seen_roles.get(rf, 0) + 1
            src = pair_map[r["pair_id"]]
            audit_sample.append({
                "pair_id": r["pair_id"],
                "role_family": rf,
                "original_resume": src["resume_text"],
                "kept_skills_in_original": src["kept_skills_in_original"],
                "intentionally_omitted_skills": src["intentionally_omitted_skills"],
                "tailored_resume": r["tailored_resume_text"],
                "automated_omitted_skills_added": r["metrics"]["omitted_skills_added"],
            })

    with open(sample_path, "w", encoding="utf-8") as f:
        json.dump({"sample_size": len(audit_sample), "items": audit_sample}, f, indent=2)

    print(f"\nSaved summary to {summary_path}")
    print(json.dumps({k: summary[k] for k in ["sample_counts", "node_schema_validity", "ats_metrics", "automated_lexical_fabrication_check", "latency_s_excluding_pacing", "tokens_and_cost"]}, indent=2))


if __name__ == "__main__":
    main()
