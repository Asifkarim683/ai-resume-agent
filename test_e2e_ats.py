import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from resume_parser import extract_resume_text
from job_scraper import scrape_job_description
from ats_checker import compute_ats_score
from interviewer import evaluate_as_interviewer
from generator import generate_outputs
from reasoning import analyze_skill_gaps

SAMPLE_JD_FALLBACK = """
Software Engineer (Python / Backend / AI)
Requirements:
- Strong proficiency in Python, FastAPI, REST APIs, and SQL databases (PostgreSQL or SQLite).
- Experience building containerized microservices with Docker and automated testing with pytest.
- Familiarity with React or TypeScript frontends and LLM orchestration (LangGraph, Pydantic).
- Focus on latency optimization, clean code, and agile delivery.
"""

print("Starting E2E ATS & Interviewer Test...")
resume_path = "my_resume.pdf" if os.path.exists("my_resume.pdf") else os.path.join("evaluation", "samples", "sample_resume.pdf")
resume_text = extract_resume_text(resume_path)

job_url = os.getenv("TEST_JOB_URL", "https://www.python.org/jobs/8240/")
try:
    job_desc = scrape_job_description(job_url)
    print(f"Loaded job description from {job_url} ({len(job_desc)} chars)")
except Exception as err:
    print(f"Live scrape failed ({err}); using bundled synthetic fallback JD.")
    job_desc = SAMPLE_JD_FALLBACK.strip()

# 1. Baseline ATS Score
baseline_ats = compute_ats_score(resume_text, job_desc)
print("=" * 60)
print(f"BASELINE ATS SCORE: {baseline_ats['overall_score']}/100 ({baseline_ats['grade']})")
print("Breakdown:", baseline_ats["breakdown"])
print("=" * 60)

# 2. Skill Gaps & Tailored Outputs
skill_gaps = analyze_skill_gaps(resume_text, job_desc)
outputs = generate_outputs(resume_text, job_desc, skill_gaps)

# 3. Post-Tailored ATS Score
tailored_ats = compute_ats_score(outputs["tailored_resume"], job_desc, outputs.get("ats_keywords"))
print(f"TAILORED ATS SCORE: {tailored_ats['overall_score']}/100 ({tailored_ats['grade']})")
delta = tailored_ats["overall_score"] - baseline_ats["overall_score"]
print(f"Improvement: {delta:+d} points")
print("=" * 60)

# 4. Interviewer Persona Review
interview = evaluate_as_interviewer(outputs["tailored_resume"], job_desc)
print("INTERVIEWER 6-SEC SCREEN VERDICT:")
print(f"Verdict: {interview['shortlist_verdict']}")
print(f"Scan: {interview['six_second_scan']}")
print("\nTOP 3 EYE-CATCHING STANDOUTS:")
for s in interview["eye_catching_standouts"]:
    print(f"  - {s}")
print("\nANTICIPATED INTERVIEW QUESTIONS:")
for q in interview["anticipated_interview_questions"]:
    print(f"  Q: {q['question']}")
    print(f"     Intent: {q['intent']}")
    print(f"     Recommended Focus: {q['recommended_focus']}")
print("=" * 60)
print("E2E Verification Complete!")
