from typing import Optional, TypedDict


class AgentState(TypedDict, total=False):
    resume_text: str          # raw extracted text from the resume PDF
    resume_path: str          # path to resume file on disk (optional)
    resume_bytes: bytes       # raw bytes of uploaded resume PDF (optional)
    job_url: str              # URL of the job posting
    job_description: str      # scraped text of the job posting
    skill_gaps: str           # LLM's analysis of missing/matching skills
    ats_keywords: list        # Top high-impact ATS keywords from job posting
    original_ats_score: dict  # Baseline ATS score of the original resume
    ats_score: dict           # Final ATS score & breakdown of the tailored resume
    interviewer_assessment: dict # Hiring manager's executive review & interview questions
    tailored_resume: str      # generated ATS-friendly resume in Markdown format
    outreach_message: str     # generated outreach message
    approved: bool            # human-in-the-loop approval flag
    user_feedback: str        # optional feedback from user when rejecting/refining
    iteration_count: int      # tracks regeneration cycles
    error: str                # error message if something fails