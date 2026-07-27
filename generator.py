import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def generate_outputs(resume_text: str, job_description: str, skill_gaps: str) -> dict:
    """
    Generates a tailored, ATS-friendly resume and a custom outreach message,
    based on the original resume, job description, and skill-gap analysis.
    """
    prompt = f"""You are an expert career coach and resume writer.

ORIGINAL RESUME:
{resume_text}

JOB DESCRIPTION:
{job_description}

SKILL GAP ANALYSIS:
{skill_gaps}

Using the above, produce two things:

1. A tailored, ATS-friendly version of the resume. Rules: plain text only,
no tables or columns, standard section headers (Summary, Skills, Experience,
Education), reframe existing experience to emphasize relevance to this job
where honestly possible. Do NOT invent skills or experience the candidate
doesn't have.

2. A short, personalized outreach message (email length, ~150 words) to a
hiring manager, referencing specific relevant experience and expressing
genuine interest in this specific role.

Format your response EXACTLY like this, with these exact markers:

===RESUME===
(tailored resume content here)

===OUTREACH===
(outreach message here)
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
    )

    full_text = response.choices[0].message.content

    # Split the response using our markers
    resume_part = full_text.split("===RESUME===")[1].split("===OUTREACH===")[0].strip()
    outreach_part = full_text.split("===OUTREACH===")[1].strip()

    return {
        "tailored_resume": resume_part,
        "outreach_message": outreach_part,
    }


if __name__ == "__main__":
    from resume_parser import extract_resume_text
    from job_scraper import scrape_job_description
    from reasoning import analyze_skill_gaps

    resume_text = extract_resume_text("my_resume.pdf")
    job_description = scrape_job_description("https://www.hirist.tech/j/detect-technologies-web-design-and-development-engineer-1654876?ref=cl_br_prm&pref=google&jobPos=1")
    skill_gaps = analyze_skill_gaps(resume_text, job_description)

    result = generate_outputs(resume_text, job_description, skill_gaps)
    print("=== TAILORED RESUME ===")
    print(result["tailored_resume"])
    print("\n=== OUTREACH MESSAGE ===")
    print(result["outreach_message"])