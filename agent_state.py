from typing import Optional, TypedDict


class AgentState(TypedDict, total=False):
    resume_text: str          # raw extracted text from the resume PDF
    resume_path: str          # path to resume file on disk (optional)
    resume_bytes: bytes       # raw bytes of uploaded resume PDF (optional)
    job_url: str              # URL of the job posting
    job_description: str      # scraped text of the job posting
    skill_gaps: str           # LLM's analysis of missing/matching skills
    ats_keywords: list        # Top high-impact ATS keywords from job posting
    tailored_resume: str      # generated ATS-friendly resume in Markdown format
    outreach_message: str     # generated outreach message
    approved: bool            # human-in-the-loop approval flag
    user_feedback: str        # optional feedback from user when rejecting/refining
    iteration_count: int      # tracks regeneration cycles
    error: str                # error message if something fails