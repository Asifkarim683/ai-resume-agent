import json
import os
from typing import Dict, List, Optional, Any
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field, ValidationError

load_dotenv()


class InterviewQuestion(BaseModel):
    question: str = Field(..., description="The interview question the hiring manager will ask.")
    intent: str = Field(..., description="Why the interviewer is asking this (the hidden evaluation criteria).")
    recommended_focus: str = Field(..., description="What the candidate should emphasize in their answer.")


class InterviewerAssessment(BaseModel):
    shortlist_verdict: str = Field(
        ...,
        description="Verdict: 'Strong Yes (Top 5%)', 'Likely Shortlist', 'Borderline', or 'Not Recommended'"
    )
    six_second_scan: str = Field(
        ...,
        description="The instant takeaway a hiring manager gets in the first 6 seconds of scanning the resume."
    )
    eye_catching_standouts: List[str] = Field(
        ...,
        description="Top 3 standout achievements or hooks that make this resume pop out from a stack of 100+ applicants."
    )
    anticipated_interview_questions: List[InterviewQuestion] = Field(
        ...,
        description="4 to 5 tailored screening questions the hiring team is guaranteed to ask."
    )
    red_flags_or_watchouts: List[str] = Field(
        default_factory=list,
        description="Potential ambiguities, gaps, or claims the interviewer will closely probe."
    )


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable missing in .env")
    return Groq(api_key=api_key)


def evaluate_as_interviewer(resume_text: str, job_description: str) -> Dict[str, Any]:
    """
    Evaluates candidate resume from the critical perspective of a Senior Technical Hiring Manager.
    """
    client = get_groq_client()

    prompt = f"""You are a seasoned Principal Engineer and Senior Hiring Manager who reviews hundreds of tech resumes weekly.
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

    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "You are an elite technical recruiter and interviewer. Always respond strictly in valid JSON adhering to the requested schema.",
            },
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
    )

    raw_content = response.choices[0].message.content
    if not raw_content:
        raise ValueError("Interviewer evaluation returned empty response from LLM.")

    try:
        data = json.loads(raw_content)
        validated = InterviewerAssessment(**data)
        return validated.model_dump()
    except (json.JSONDecodeError, ValidationError) as err:
        raise ValueError(f"Failed to parse interviewer assessment JSON: {err}\nContent: {raw_content[:200]}")


if __name__ == "__main__":
    from resume_parser import extract_resume_text
    from job_scraper import scrape_job_description

    if os.path.exists("my_resume.pdf"):
        resume_text = extract_resume_text("my_resume.pdf")
        job_desc = scrape_job_description("https://www.python.org/jobs/8126/")
        assessment = evaluate_as_interviewer(resume_text, job_desc)
        print("Verdict:", assessment["shortlist_verdict"])
        print("6-Second Scan:", assessment["six_second_scan"])
        print("Standouts:", assessment["eye_catching_standouts"])
