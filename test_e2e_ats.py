import sys
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from resume_parser import extract_resume_text
from job_scraper import scrape_job_description
from ats_checker import compute_ats_score
from interviewer import evaluate_as_interviewer
from generator import generate_outputs
from reasoning import analyze_skill_gaps

print('Starting E2E ATS & Interviewer Test...')
resume_text = extract_resume_text('my_resume.pdf')
job_desc = scrape_job_description('https://www.python.org/jobs/8126/')

# 1. Baseline ATS Score
baseline_ats = compute_ats_score(resume_text, job_desc)
print('='*60)
print(f'📊 BASELINE ATS SCORE: {baseline_ats["overall_score"]}/100 ({baseline_ats["grade"]})')
print('Breakdown:', baseline_ats['breakdown'])
print('='*60)

# 2. Skill Gaps & Tailored Outputs
skill_gaps = analyze_skill_gaps(resume_text, job_desc)
outputs = generate_outputs(resume_text, job_desc, skill_gaps)

# 3. Post-Tailored ATS Score
tailored_ats = compute_ats_score(outputs['tailored_resume'], job_desc, outputs.get('ats_keywords'))
print(f'🎯 TAILORED ATS SCORE: {tailored_ats["overall_score"]}/100 ({tailored_ats["grade"]})')
delta = tailored_ats["overall_score"] - baseline_ats["overall_score"]
print(f'📈 Improvement: +{delta}%')
print('='*60)

# 4. Interviewer Persona Review
interview = evaluate_as_interviewer(outputs['tailored_resume'], job_desc)
print('💼 INTERVIEWER 6-SEC SCREEN VERDICT:')
print(f'Verdict: {interview["shortlist_verdict"]}')
print(f'Scan: {interview["six_second_scan"]}')
print('\n⭐ TOP 3 EYE-CATCHING STANDOUTS:')
for s in interview['eye_catching_standouts']:
    print(f'  • {s}')
print('\n🎯 ANTICIPATED INTERVIEW QUESTIONS:')
for q in interview['anticipated_interview_questions']:
    print(f'  ❓ {q["question"]}')
    print(f'     Intent: {q["intent"]}')
    print(f'     Recommended Focus: {q["recommended_focus"]}')
print('='*60)
print('✅ E2E Verification Complete!')
