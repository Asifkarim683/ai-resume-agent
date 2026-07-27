from typing import TypedDict


class AgentState(TypedDict):
    resume_text: str          # raw extracted text from the resume PDF
    resume_path: str
    job_url: str               # URL of the job posting
    job_description: str       # scraped text of the job posting
    skill_gaps: str            # LLM's analysis of missing/matching skills
    tailored_resume: str       # generated ATS-friendly resume
    outreach_message: str      # generated outreach message
    approved: bool             # human-in-the-loop approval flag