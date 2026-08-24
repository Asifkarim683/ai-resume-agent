import json
import os
from typing import Optional
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field, ValidationError

load_dotenv()


class TailoredOutput(BaseModel):
    tailored_resume: str = Field(
        ...,
        description="A tailored, ATS-friendly version of the resume in structured plain text with standard headers."
    )
    outreach_message: str = Field(
        ...,
        description="A short, personalized outreach email (~150 words) to a hiring manager."
    )


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is missing. Please set it in your .env file.")
    return Groq(api_key=api_key)


def generate_outputs(
    resume_text: str,
    job_description: str,
    skill_gaps: str,
    user_feedback: Optional[str] = None,
) -> dict:
    """
    Generates a tailored, ATS-friendly resume and a custom outreach message
    using Groq with guaranteed JSON structured output (response_format).
    """
    client = get_groq_client()

    feedback_instruction = ""
    if user_feedback and user_feedback.strip():
        feedback_instruction = f"""
USER REFINEMENT INSTRUCTIONS (The user requested these specific adjustments to the previous draft):
{user_feedback}
Please strictly apply these user requested adjustments while following all other guidelines.
"""

    prompt = f"""You are an expert career coach, ATS specialist, and executive resume writer.

ORIGINAL CANDIDATE RESUME:
{resume_text}

TARGET JOB DESCRIPTION:
{job_description}

SKILL GAP ANALYSIS:
{skill_gaps}
{feedback_instruction}
Using the above information, generate two production-quality outputs:

1. 'tailored_resume': A tailored, ATS-friendly version of the resume.
   Rules:
   - Plain text formatting with clear standard section headers: SUMMARY, TECHNICAL SKILLS, EXPERIENCE, EDUCATION, and PROJECTS/CERTIFICATIONS if applicable.
   - Reframe existing experience to highlight keywords and competencies from the job description where honestly possible.
   - Quantify achievements and use strong action verbs.
   - Do NOT fabricate companies, degrees, dates, or skills the candidate clearly does not possess.

2. 'outreach_message': A compelling, personalized outreach message (~150 words) tailored to a hiring manager or recruiter.
   - Reference specific relevant achievements that solve the company's stated needs.
   - Maintain a professional, confident, and engaging tone.

You MUST respond strictly with a valid JSON object matching this schema:
{{
  "tailored_resume": "string containing the full tailored ATS resume",
  "outreach_message": "string containing the personalized outreach email"
}}
"""

    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "You are a professional resume optimization AI. Always respond strictly in valid JSON format adhering to the requested schema.",
            },
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
    )

    raw_content = response.choices[0].message.content
    if not raw_content:
        raise ValueError("Groq returned an empty response.")

    try:
        data = json.loads(raw_content)
        validated = TailoredOutput(**data)
        return {
            "tailored_resume": validated.tailored_resume,
            "outreach_message": validated.outreach_message,
        }
    except (json.JSONDecodeError, ValidationError) as err:
        # Fallback in the rare event of malformed JSON
        raise ValueError(f"Failed to parse structured LLM response into schema: {err}\nRaw content: {raw_content[:200]}")


if __name__ == "__main__":
    from resume_parser import extract_resume_text
    from job_scraper import scrape_job_description
    from reasoning import analyze_skill_gaps

    if os.path.exists("my_resume.pdf"):
        resume_text = extract_resume_text("my_resume.pdf")
        job_description = scrape_job_description(
            "https://apna.co/job/jabalpur/human-resources-executive-552301528"
        )
        skill_gaps = analyze_skill_gaps(resume_text, job_description)

        result = generate_outputs(resume_text, job_description, skill_gaps)
        print("=== TAILORED RESUME ===")
        print(result["tailored_resume"][:400] + "...\n")
        print("=== OUTREACH MESSAGE ===")
        print(result["outreach_message"])