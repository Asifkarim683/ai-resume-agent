import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def analyze_skill_gaps(resume_text: str, job_description: str) -> str:
    """
    Uses an LLM to compare resume content against a job description
    and identify matching skills, missing skills, and gaps to address.
    """
    prompt = f"""You are an expert technical recruiter. Compare the candidate's resume
against the job description below.

RESUME:
{resume_text}

JOB DESCRIPTION:
{job_description}

Provide your analysis in this exact structure:
1. MATCHING SKILLS: skills/experience the candidate has that align with the job
2. MISSING SKILLS: requirements in the job posting the resume doesn't demonstrate
3. SUGGESTIONS: specific ways the candidate could reframe existing experience to better match this role
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    from resume_parser import extract_resume_text
    from job_scraper import scrape_job_description

    resume_text = extract_resume_text("my_resume.pdf")
    job_description = scrape_job_description("https://www.hirist.tech/j/detect-technologies-web-design-and-development-engineer-1654876?ref=cl_br_prm&pref=google&jobPos=1")

    result = analyze_skill_gaps(resume_text, job_description)
    print(result)