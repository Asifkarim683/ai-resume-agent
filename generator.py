import json
import os
from typing import Optional
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field, ValidationError

load_dotenv()


class TailoredOutput(BaseModel):
    ats_keywords: list[str] = Field(
        default_factory=list,
        description="Top 10-15 high-impact ATS keywords, technologies, domain terms, and core competencies extracted from the target job posting."
    )
    tailored_resume: str = Field(
        ...,
        description="A tailored, ATS-friendly resume formatted in clean, professional GitHub-flavored Markdown."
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
    Generates high-impact ATS keywords, a tailored Markdown-formatted ATS resume,
    and a custom recruiter outreach message using Groq with JSON structured output.
    """
    client = get_groq_client()

    feedback_instruction = ""
    if user_feedback and user_feedback.strip():
        feedback_instruction = f"""
USER REFINEMENT INSTRUCTIONS (The user requested these specific adjustments to the previous draft):
{user_feedback}
Please strictly apply these user requested adjustments while following all other guidelines.
"""

    prompt = f"""You are an expert career coach, ATS algorithm specialist, and executive resume writer.

ORIGINAL CANDIDATE RESUME:
{resume_text}

TARGET JOB DESCRIPTION:
{job_description}

SKILL GAP ANALYSIS:
{skill_gaps}
{feedback_instruction}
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
            "ats_keywords": validated.ats_keywords,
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