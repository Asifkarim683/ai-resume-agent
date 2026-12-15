"""
Deterministic generator for N=30 anonymized synthetic resume & job description pairs.
Created strictly for evaluation of ResuForge AI with a fixed random seed (SEED=42).
All names, emails, companies, and institutions are completely fictional/synthetic.
"""
import json
import os
import random
from typing import Dict, List

SEED = 42

ROLE_TEMPLATES: List[Dict] = [
    {
        "role_family": "python_backend",
        "titles": [
            "Junior Python Backend Engineer",
            "Associate Backend Developer (Python)",
            "Backend Software Engineer - APIs",
            "Python Microservices Engineer",
            "Entry-Level Platform Engineer (Python)",
        ],
        "jd_core": [
            "Python", "FastAPI", "PostgreSQL", "Docker", "REST APIs",
            "pytest", "Redis", "SQL", "Git", "CI/CD"
        ],
        "jd_template": (
            "{title} at FictionalTech Corp\n"
            "We are hiring a {title} to build scalable backend services.\n"
            "Requirements:\n"
            "- Strong proficiency in Python and REST APIs using FastAPI.\n"
            "- Relational database experience with PostgreSQL and SQL query tuning.\n"
            "- Containerization with Docker, caching with Redis, and CI/CD via GitHub Actions.\n"
            "- Automated unit and integration testing using pytest and Git workflows.\n"
        ),
        "candidate_skills_pool": ["Python", "FastAPI", "Flask", "SQL", "SQLite", "PostgreSQL", "Git", "Docker", "pytest", "HTML"],
        "project_pool": [
            ("TaskFlow API", "Built a REST API service with Python and FastAPI handling 1500 daily requests with 84% pytest coverage."),
            ("Inventory Sync Service", "Worked on SQL queries and caching scripts that cut report time by 22% for 80 internal staff."),
            ("Order Webhook Worker", "Implemented background job queues and Docker setup for local testing across 3 microservices."),
        ],
    },
    {
        "role_family": "fullstack_js",
        "titles": [
            "Junior Full-Stack Developer (React/Node)",
            "Frontend-Focused Full-Stack Engineer",
            "Associate Web Application Engineer",
            "TypeScript & React Software Engineer",
            "Full-Stack Product Developer",
        ],
        "jd_core": [
            "React", "TypeScript", "JavaScript", "Node.js", "Next.js",
            "PostgreSQL", "REST APIs", "Tailwind CSS", "Docker", "Git"
        ],
        "jd_template": (
            "{title} at Nimbus Web Labs\n"
            "Join our product engineering team as a {title}.\n"
            "Requirements:\n"
            "- Production or project experience with React, TypeScript, Next.js, and JavaScript.\n"
            "- Backend development with Node.js, REST APIs, and PostgreSQL.\n"
            "- Responsive UI styling with Tailwind CSS, Dockerized dev workflows, and Git.\n"
        ),
        "candidate_skills_pool": ["JavaScript", "TypeScript", "React", "Node.js", "Next.js", "HTML", "CSS", "Tailwind CSS", "PostgreSQL", "Git"],
        "project_pool": [
            ("PulseBoard Dashboard", "Built a React and TypeScript analytics portal serving 250 active users with 28% faster initial render."),
            ("Campus Event Hub", "Developed full-stack REST APIs with Node.js and PostgreSQL supporting 12 student clubs."),
            ("Storefront UI Kit", "Styled 18 reusable components in Tailwind CSS and JavaScript, reducing UI bug reports by 35%."),
        ],
    },
    {
        "role_family": "ai_ml_engineer",
        "titles": [
            "Junior Applied AI Engineer",
            "Associate ML & LLM Systems Engineer",
            "AI Application Developer",
            "NLP & RAG Systems Engineer",
            "Entry-Level Machine Learning Engineer",
        ],
        "jd_core": [
            "Python", "PyTorch", "LangGraph", "RAG", "FastAPI",
            "Pydantic", "Docker", "LLMs", "scikit-learn", "SQL"
        ],
        "jd_template": (
            "{title} at VectorBridge AI\n"
            "Looking for a {title} to build reliable LLM and ML applications.\n"
            "Requirements:\n"
            "- Solid Python foundations with PyTorch, scikit-learn, and FastAPI.\n"
            "- Experience building LLM workflows with LangGraph, RAG pipelines, and Pydantic structured outputs.\n"
            "- Containerized deployment with Docker and SQL data stores.\n"
        ),
        "candidate_skills_pool": ["Python", "PyTorch", "LangGraph", "LangChain", "RAG", "FastAPI", "Pydantic", "scikit-learn", "Docker", "SQL"],
        "project_pool": [
            ("Support Triage Agent", "Built a multi-step LangGraph workflow with Pydantic validation across 120 test tickets."),
            ("Medical Image Classifier", "Trained a PyTorch CNN model achieving 91.4% validation accuracy on 3000 labeled scans."),
            ("Policy QA RAG Service", "Implemented FastAPI document retrieval and chunking over 450 PDF pages with citation checks."),
        ],
    },
    {
        "role_family": "java_spring",
        "titles": [
            "Junior Java Backend Developer",
            "Associate Spring Boot Engineer",
            "Java Microservices Developer",
            "Backend Software Engineer (Java)",
            "Graduate Enterprise Application Engineer",
        ],
        "jd_core": [
            "Java", "Spring Boot", "MySQL", "REST APIs", "Docker",
            "Maven", "JUnit", "JWT", "Git", "Microservices"
        ],
        "jd_template": (
            "{title} at Apex Ledger Systems\n"
            "We are seeking a {title} for enterprise backend services.\n"
            "Requirements:\n"
            "- Core Java and Spring Boot development building secure REST APIs with JWT authentication.\n"
            "- Relational schema design in MySQL, automated tests with JUnit, and builds via Maven.\n"
            "- Familiarity with Microservices, Docker, and Git.\n"
        ),
        "candidate_skills_pool": ["Java", "Spring Boot", "MySQL", "REST APIs", "JWT", "Maven", "JUnit", "Docker", "Git", "SQL"],
        "project_pool": [
            ("JudgeCore Platform", "Built a Java and Spring Boot submission API with JWT role checks supporting 50 concurrent users."),
            ("Billing Ledger Service", "Designed 8 normalized MySQL tables and JUnit tests reaching 78% line coverage."),
            ("Auth Gateway Module", "Packaged Spring Boot authentication service with Maven and Docker Compose."),
        ],
    },
    {
        "role_family": "data_analyst",
        "titles": [
            "Junior Data Analyst",
            "Associate Business Intelligence Analyst",
            "Product Analytics Engineer",
            "SQL & Python Data Analyst",
            "Operations Data Specialist",
        ],
        "jd_core": [
            "SQL", "Python", "pandas", "Power BI", "Tableau",
            "ETL", "Excel", "Statistics", "PostgreSQL", "Git"
        ],
        "jd_template": (
            "{title} at Meridian Insights\n"
            "Hiring a {title} to turn product telemetry into clear decisions.\n"
            "Requirements:\n"
            "- Advanced SQL (PostgreSQL) and Python (pandas) for data cleaning and ETL workflows.\n"
            "- Dashboarding in Power BI or Tableau alongside Excel reporting.\n"
            "- Applied Statistics for funnel analysis and Git version control.\n"
        ),
        "candidate_skills_pool": ["SQL", "Python", "pandas", "PostgreSQL", "Power BI", "Tableau", "Excel", "Statistics", "ETL", "Git"],
        "project_pool": [
            ("Retail Churn Workbook", "Analyzed 45000 customer rows using Python pandas and SQL, identifying 3 key retention segments."),
            ("Ops KPI Dashboard", "Built Power BI and Excel reporting tracking 12 weekly logistics metrics, saving 4 hours per week."),
            ("ETL Pipeline Script", "Automated PostgreSQL data ingestion scripts cutting manual CSV cleanup by 60%."),
        ],
    },
    {
        "role_family": "devops_cloud",
        "titles": [
            "Junior DevOps Engineer",
            "Associate Cloud & SRE Engineer",
            "Build & Release Automation Engineer",
            "Platform Infrastructure Trainee",
            "Cloud Operations Engineer",
        ],
        "jd_core": [
            "Docker", "Kubernetes", "AWS", "Terraform", "GitHub Actions",
            "Linux", "Python", "CI/CD", "Bash", "Git"
        ],
        "jd_template": (
            "{title} at Stratosphere Cloud\n"
            "We need a {title} to automate deployments and keep services reliable.\n"
            "Requirements:\n"
            "- Hands-on Linux, Bash, Python scripting, and Git.\n"
            "- Containerization with Docker and orchestration basics in Kubernetes.\n"
            "- CI/CD pipelines with GitHub Actions, Infrastructure-as-Code with Terraform, and AWS cloud services.\n"
        ),
        "candidate_skills_pool": ["Docker", "Linux", "Bash", "Python", "GitHub Actions", "AWS", "Terraform", "Kubernetes", "CI/CD", "Git"],
        "project_pool": [
            ("CI Build Runner", "Configured GitHub Actions CI/CD workflows running lint and unit tests across 6 repositories."),
            ("Containerized App Stack", "Created multi-stage Docker images reducing image size by 42% on Linux hosts."),
            ("Cloud Provisioning Lab", "Wrote Terraform and Bash scripts to deploy test EC2 and S3 environments on AWS."),
        ],
    },
]

SYNTHETIC_FIRST_NAMES = [
    "Alex", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Avery", "Quinn",
    "Skyler", "Cameron", "Drew", "Reese", "Parker", "Rowan", "Sage", "Hayden",
    "Jamie", "Logan", "Peyton", "Charlie", "Devon", "Emerson", "Finley", "Kendall",
    "Blake", "Dakota", "Elliot", "Harper", "Kai", "Nico"
]
SYNTHETIC_LAST_NAMES = [
    "Rivera", "Patel", "Chen", "Kim", "Nair", "Brooks", "Diaz", "Singh",
    "Meyer", "okafor", "Sato", "Rao", "Bennett", "Kulkarni", "Silva", "Reed",
    "Sharma", "Torres", "Gupta", "Morales", "Vargas", "Bose", "Foster", "Iyer",
    "Kaur", "Mendez", "Desai", "Cole", "Verma", "Park"
]
COMPANIES = [
    "Northstar Digital", "BluePeak Systems", "Vertex Software", "Crestline Tech",
    "Harborview Labs", "Oakridge Solutions", "SignalCraft Inc", "BrightPath Apps"
]


def build_minimal_pdf_bytes(text: str) -> bytes:
    """Create valid single-page selectable-text PDF bytes from plain text lines."""
    lines = [ln[:95] for ln in text.splitlines() if ln.strip()][:48]
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    content_ops = ["BT", "/F1 9 Tf", "40 760 Td", "13 TL"]
    for idx, line in enumerate(lines):
        if idx == 0:
            content_ops.append(f"({esc(line)}) Tj")
        else:
            content_ops.append(f"T* ({esc(line)}) Tj")
    content_ops.append("ET")
    stream_data = "\n".join(content_ops).encode("latin-1", errors="replace")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("latin-1") + stream_data + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1"))
    return bytes(pdf)


def generate_dataset(output_path: str = None, seed: int = SEED) -> List[Dict]:
    rng = random.Random(seed)
    pairs: List[Dict] = []
    idx = 0

    for role in ROLE_TEMPLATES:
        for variant in range(5):
            name = f"{SYNTHETIC_FIRST_NAMES[idx]} {SYNTHETIC_LAST_NAMES[idx].capitalize()}"
            slug = name.lower().replace(" ", ".")
            title = role["titles"][variant]
            company = COMPANIES[(idx + variant) % len(COMPANIES)]

            # Deliberately include 5 to 7 skills out of 10 so original resume has real keyword gaps
            skill_count = 5 + (variant % 3)  # 5, 6, or 7 skills
            kept_skills = rng.sample(role["candidate_skills_pool"], skill_count)
            missing_intentional = [k for k in role["jd_core"] if k not in kept_skills]

            # Vary resume quality: some omit PROJECTS header or use weaker verbs so ATS baseline varies realistically
            include_projects_header = (variant % 2 == 0)
            exp_verb = "Worked on" if variant % 2 == 1 else "Developed"
            projects = rng.sample(role["project_pool"], 2)

            resume_lines = [
                f"{name}",
                f"Email: {slug}@example.com | GitHub: github.com/{slug.replace('.', '-')}",
                "SUMMARY",
                f"B.Tech Computer Science student with internship experience seeking {title} roles.",
                "SKILLS",
                ", ".join(kept_skills),
                "EXPERIENCE",
                f"Software Engineering Trainee, {company} (Jan 2026 - May 2026)",
                f"- {exp_verb} internal application modules and fixed bugs during QA testing.",
                f"- Collaborated with 3 engineers using {kept_skills[0]} and {kept_skills[1]}.",
            ]
            if include_projects_header:
                resume_lines.append("PROJECTS")
            else:
                resume_lines.append("ACADEMIC WORK")

            for pname, pdesc in projects:
                resume_lines.append(f"{pname}: {pdesc}")

            resume_lines.extend([
                "EDUCATION",
                f"B.Tech in Computer Science, Example State University (Expected {2026 + (variant % 2)})",
            ])

            resume_text = "\n".join(resume_lines)
            job_description = role["jd_template"].format(title=title)

            # Compute exact skills present vs absent in the generated resume_text
            import re as _re
            actually_present = [
                k for k in role["jd_core"]
                if _re.search(r"(?i)\b" + _re.escape(k.lower()) + r"\b", resume_text)
            ]
            actually_absent = [k for k in role["jd_core"] if k not in actually_present]

            pairs.append({
                "pair_id": f"pair_{idx+1:02d}",
                "synthetic": True,
                "anonymized": True,
                "role_family": role["role_family"],
                "job_title": title,
                "target_keywords": role["jd_core"],
                "kept_skills_in_original": kept_skills,
                "skills_present_in_original": actually_present,
                "intentionally_omitted_skills": actually_absent,
                "resume_text": resume_text,
                "job_description": job_description,
            })
            idx += 1

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"seed": seed, "count": len(pairs), "synthetic_note": "Generated deterministically for evaluation; all identities fictional.", "pairs": pairs}, f, indent=2)

    return pairs


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "dataset_30.json")
    data = generate_dataset(out, seed=SEED)
    print(f"Generated {len(data)} anonymized synthetic pairs at {out} (seed={SEED})")
