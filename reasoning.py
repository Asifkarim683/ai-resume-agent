import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is missing. Please set it in your .env file.")
    return Groq(api_key=api_key)


def analyze_skill_gaps(resume_text: str, job_description: str) -> str:
    """
    Uses an LLM to compare resume content against a job description
    and identify matching skills, missing skills, and actionable reframing suggestions.
    """
    client = get_groq_client()

    prompt = f"""You are an expert technical recruiter and talent advisor.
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

    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )

    content = response.choices[0].message.content
    if not content:
        raise ValueError("LLM returned empty skill gap analysis.")
    return content.strip()


if __name__ == "__main__":
    from resume_parser import extract_resume_text
    from job_scraper import scrape_job_description

    if os.path.exists("my_resume.pdf"):
        resume_text = extract_resume_text("my_resume.pdf")
        job_description = scrape_job_description("https://apna.co/job/jabalpur/human-resources-executive-552301528")
        result = analyze_skill_gaps(resume_text, job_description)
        print("=== SKILL GAPS ===")
        print(result)
    else:
        print("my_resume.pdf not found for testing.")