"""
Post-processes raw JSONL evaluation logs in evaluation/results/ without altering raw records.
Computes metrics over both:
  (a) all runs where generate_outputs succeeded (tailored resume & ATS metrics), and
  (b) full end-to-end runs where every node including interviewer succeeded.
Also exports a stratified sample of 12 tailored resumes (2 per role family) for manual fabrication audit.
"""
import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional


GROQ_PRICING_PER_1M = {
    "openai/gpt-oss-120b": {"input": 0.33, "output": 0.71},
    "openai/gpt-oss-20b": {"input": 0.17, "output": 0.36},
}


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


def stats(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"n": 0, "mean": 0.0, "min": 0.0, "max": 0.0, "p50": 0.0, "p95": 0.0}
    return {
        "n": len(vals),
        "mean": round(sum(vals) / len(vals), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "p50": round(percentile(vals, 50), 4),
        "p95": round(percentile(vals, 95), 4),
    }


def analyze_jsonl(jsonl_path: str, dataset_path: str, model: str, out_summary_path: str, out_sample_path: Optional[str] = None) -> Dict[str, Any]:
    with open(jsonl_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    with open(dataset_path, encoding="utf-8") as f:
        ds = json.load(f)
    pair_map = {p["pair_id"]: p for p in ds["pairs"]}

    n_runs = len(records)
    gen_valid_runs = [r for r in records if r["nodes"].get("generate_outputs", {}).get("schema_valid")]
    full_valid_runs = [r for r in records if not r.get("run_failed")]

    # Per-node schema validity & error breakdown
    node_names = ["parse_resume", "analyze_gaps", "generate_outputs", "interviewer"]
    node_stats = {}
    for nn in node_names:
        att = [r["nodes"][nn] for r in records if nn in r["nodes"]]
        val = [x for x in att if x.get("schema_valid")]
        errs = [x.get("error") for x in att if not x.get("schema_valid") and x.get("error")]
        err_types: Dict[str, int] = {}
        for e in errs:
            head = e.split("\n")[0][:120]
            err_types[head] = err_types.get(head, 0) + 1
        node_stats[nn] = {
            "attempted": len(att),
            "valid": len(val),
            "failed": len(att) - len(val),
            "schema_valid_rate": round(len(val) / len(att), 4) if att else 0.0,
            "error_summary": err_types,
        }

    # ATS metrics over all runs with valid TailoredOutput (gen_valid_runs)
    base_ats = [r["metrics"]["baseline_ats_score"] for r in gen_valid_runs]
    tail_ats = [r["metrics"]["tailored_ats_score"] for r in gen_valid_runs]
    delta_ats = [r["metrics"]["ats_score_delta"] for r in gen_valid_runs]
    base_cov = [r["metrics"]["baseline_jd_keyword_coverage"] for r in gen_valid_runs]
    tail_cov = [r["metrics"]["tailored_jd_keyword_coverage"] for r in gen_valid_runs]
    delta_cov = [r["metrics"]["jd_keyword_coverage_delta"] for r in gen_valid_runs]
    md_valid = [r for r in gen_valid_runs if r["metrics"]["markdown_check"]["valid_markdown_structure"]]
    fab_flagged = [r for r in gen_valid_runs if r["metrics"]["any_omitted_skill_added"]]

    # Latency & Tokens across all 3-call runs (runs that reached interviewer API call)
    three_call_runs = [r for r in records if "metrics" in r]
    lat_3call = [r["metrics"]["latency_s_excluding_pacing"] for r in three_call_runs]

    # Sum tokens across ALL attempted runs (including partial runs before failure)
    all_prompt_toks = []
    all_comp_toks = []
    all_tot_toks = []
    for r in records:
        pt = sum(r["nodes"][nn].get("prompt_tokens", 0) for nn in ("analyze_gaps", "generate_outputs", "interviewer") if nn in r["nodes"])
        ct = sum(r["nodes"][nn].get("completion_tokens", 0) for nn in ("analyze_gaps", "generate_outputs", "interviewer") if nn in r["nodes"])
        all_prompt_toks.append(pt)
        all_comp_toks.append(ct)
        all_tot_toks.append(pt + ct)

    three_prompt_toks = [r["metrics"]["prompt_tokens"] for r in three_call_runs]
    three_comp_toks = [r["metrics"]["completion_tokens"] for r in three_call_runs]
    three_tot_toks = [r["metrics"]["total_tokens"] for r in three_call_runs]

    pricing = GROQ_PRICING_PER_1M.get(model)
    if pricing and three_prompt_toks:
        mean_p = sum(three_prompt_toks) / len(three_prompt_toks)
        mean_c = sum(three_comp_toks) / len(three_comp_toks)
        est_cost = round((mean_p / 1e6) * pricing["input"] + (mean_c / 1e6) * pricing["output"], 6)
    else:
        est_cost = None

    # Repeat variance across repeats (using gen_valid_runs so we measure real variance on ATS/keywords!)
    by_pair: Dict[str, List[Dict]] = {}
    for r in gen_valid_runs:
        by_pair.setdefault(r["pair_id"], []).append(r)

    per_pair_repeats = []
    for pid, grp in sorted(by_pair.items()):
        if len(grp) > 1:
            sc = [g["metrics"]["tailored_ats_score"] for g in grp]
            cov = [g["metrics"]["tailored_jd_keyword_coverage"] for g in grp]
            lat = [g["metrics"]["latency_s_excluding_pacing"] for g in grp]
            tok = [g["metrics"]["total_tokens"] for g in grp]
            per_pair_repeats.append({
                "pair_id": pid,
                "repeats_valid": len(grp),
                "ats_score_mean": round(sum(sc) / len(sc), 2),
                "ats_score_min": min(sc),
                "ats_score_max": max(sc),
                "ats_score_range": max(sc) - min(sc),
                "cov_mean": round(sum(cov) / len(cov), 4),
                "cov_min": min(cov),
                "cov_max": max(cov),
                "cov_range": round(max(cov) - min(cov), 4),
                "latency_mean_s": round(sum(lat) / len(lat), 3),
                "latency_range_s": round(max(lat) - min(lat), 3),
                "tokens_mean": round(sum(tok) / len(tok), 1),
            })

    total_retries = sum(r.get("retries", 0) for r in records)
    total_llm_calls = sum(len([nn for nn in ("analyze_gaps", "generate_outputs", "interviewer") if nn in r["nodes"]]) for r in records) + total_retries

    summary = {
        "model": model,
        "source_jsonl": os.path.relpath(jsonl_path, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "counts": {
            "total_runs_attempted": n_runs,
            "unique_pairs": len(set(r["pair_id"] for r in records)),
            "generate_outputs_valid_runs": len(gen_valid_runs),
            "full_pipeline_valid_runs": len(full_valid_runs),
            "end_to_end_run_failure_rate": round((n_runs - len(full_valid_runs)) / n_runs, 4) if n_runs else 0.0,
            "total_api_retries": total_retries,
            "total_llm_calls_including_retries": total_llm_calls,
            "api_retry_rate_per_call": round(total_retries / total_llm_calls, 4) if total_llm_calls else 0.0,
            "api_retry_rate_per_run": round(total_retries / n_runs, 4) if n_runs else 0.0,
        },
        "node_schema_validity": node_stats,
        "ats_and_rewriting_metrics_over_valid_tailored_runs": {
            "sample_size_runs": len(gen_valid_runs),
            "baseline_ats_score": stats(base_ats),
            "tailored_ats_score": stats(tail_ats),
            "ats_score_delta": stats(delta_ats),
            "baseline_jd_keyword_coverage": stats(base_cov),
            "tailored_jd_keyword_coverage": stats(tail_cov),
            "jd_keyword_coverage_delta": stats(delta_cov),
            "valid_markdown_structure_count": len(md_valid),
            "valid_markdown_structure_rate": round(len(md_valid) / len(gen_valid_runs), 4) if gen_valid_runs else 0.0,
            "automated_omitted_jd_skill_added_runs": len(fab_flagged),
            "automated_omitted_jd_skill_added_rate": round(len(fab_flagged) / len(gen_valid_runs), 4) if gen_valid_runs else 0.0,
        },
        "latency_s_excluding_pacing_3call_runs": stats(lat_3call),
        "per_node_latency_s": {
            nn: stats([r["nodes"][nn]["latency_s"] for r in records if nn in r["nodes"] and r["nodes"][nn].get("latency_s", 0) > 0])
            for nn in node_names
        },
        "tokens_3call_runs": {
            "prompt_tokens": stats(three_prompt_toks),
            "completion_tokens": stats(three_comp_toks),
            "total_tokens": stats(three_tot_toks),
            "estimated_on_demand_cost_per_run_usd": est_cost,
        },
        "tokens_all_runs_including_early_failures": {
            "total_prompt_tokens": sum(all_prompt_toks),
            "total_completion_tokens": sum(all_comp_toks),
            "total_tokens": sum(all_tot_toks),
        },
        "repeat_variance": {
            "pairs_with_multiple_valid_repeats": len(per_pair_repeats),
            "mean_ats_score_range": round(sum(x["ats_score_range"] for x in per_pair_repeats) / len(per_pair_repeats), 4) if per_pair_repeats else None,
            "max_ats_score_range": max((x["ats_score_range"] for x in per_pair_repeats), default=None),
            "mean_keyword_coverage_range": round(sum(x["cov_range"] for x in per_pair_repeats) / len(per_pair_repeats), 4) if per_pair_repeats else None,
            "per_pair": per_pair_repeats,
        },
    }

    with open(out_summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if out_sample_path:
        # Export 12 stratified tailored resumes (2 per role family) from repeat==1 (or earliest repeat)
        seen_roles: Dict[str, int] = {}
        seen_pairs = set()
        sample_items = []
        for r in sorted(gen_valid_runs, key=lambda x: (x["repeat"], x["pair_id"])):
            rf = r["role_family"]
            pid = r["pair_id"]
            if pid in seen_pairs:
                continue
            if seen_roles.get(rf, 0) < 2 and len(sample_items) < 12:
                seen_roles[rf] = seen_roles.get(rf, 0) + 1
                seen_pairs.add(pid)
                src = pair_map[pid]
                sample_items.append({
                    "pair_id": pid,
                    "role_family": rf,
                    "original_resume": src["resume_text"],
                    "kept_skills_in_original": src["kept_skills_in_original"],
                    "intentionally_omitted_skills": src["intentionally_omitted_skills"],
                    "tailored_resume": r["tailored_resume_text"],
                    "automated_omitted_skills_added": r["metrics"]["omitted_skills_added"],
                })
        with open(out_sample_path, "w", encoding="utf-8") as f:
            json.dump({"sample_size": len(sample_items), "items": sample_items}, f, indent=2)

    return summary


if __name__ == "__main__":
    from typing import Optional
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sample-out", default=None)
    args = parser.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ds_path = os.path.join(repo, "evaluation", "dataset_30.json")
    res = analyze_jsonl(args.jsonl, ds_path, args.model, args.out, args.sample_out)
    print(json.dumps(res, indent=2))
