import re
from typing import Dict, List, Optional, Any

POWER_ACTION_VERBS = [
    "accelerated", "achieved", "architected", "automated", "built", "championed",
    "collaborated", "crafted", "delivered", "deployed", "designed", "developed",
    "engineered", "enhanced", "established", "executed", "expanded", "formulated",
    "generated", "implemented", "improved", "increased", "initiated", "integrated",
    "launched", "lead", "led", "managed", "maximized", "mentored", "minimized",
    "modernized", "optimized", "orchestrated", "overhauled", "pioneered", "reduced",
    "refactored", "resolved", "restructured", "scaled", "simplified", "spearheaded",
    "streamlined", "strengthened", "transformed", "upgraded"
]

STANDARD_SECTIONS = [
    "summary", "experience", "education", "skills", "projects"
]


def extract_keywords_from_text(text: str) -> List[str]:
    """
    Extracts prominent technical terms and domain keywords from job text.
    """
    words = re.findall(r'\b[A-Za-z0-9\+\#\.\-]{2,20}\b', text)
    stopwords = {
        "and", "the", "for", "with", "this", "that", "you", "are", "from", "will",
        "our", "team", "work", "have", "your", "looking", "join", "about", "what",
        "who", "role", "requirements", "responsibilities", "experience", "ability"
    }
    candidates = []
    seen = set()
    for w in words:
        wl = w.lower()
        if wl not in stopwords and len(w) > 2 and not w.isdigit():
            if wl not in seen:
                seen.add(wl)
                candidates.append(w)
    return candidates[:30]


def compute_ats_score(
    resume_text: str,
    job_description: str,
    target_keywords: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Evaluates a resume against a target job description and returns detailed ATS metrics.
    """
    resume_lower = resume_text.lower()
    job_lower = job_description.lower()

    # 1. Keywords Evaluation (40% weight)
    keywords = target_keywords if target_keywords else extract_keywords_from_text(job_description)
    matched_keywords = []
    missing_keywords = []

    for kw in keywords:
        clean_kw = kw.strip()
        if not clean_kw:
            continue
        # Use regex boundary matching
        pattern = r'(?i)\b' + re.escape(clean_kw.lower()) + r'\b'
        if re.search(pattern, resume_lower):
            matched_keywords.append(clean_kw)
        else:
            missing_keywords.append(clean_kw)

    total_kw = len(keywords) or 1
    keyword_match_ratio = len(matched_keywords) / total_kw
    keyword_score = int(min(100, keyword_match_ratio * 100))

    # 2. Quantifiable Impact & Metrics Evaluation (25% weight)
    # Detect percentages (30%), multipliers (2x), dollar amounts (), counts (10+ projects, 5 hackathons)
    metric_patterns = [
        r'\b\d+%\b',
        r'\b\d+\+\b',
        r'\b\$\d+[\d,]*[kKmMbB]?\b',
        r'\b\d+x\b',
        r'\b\d+\s*(?:users|clients|projects|seconds|ms|teams|services|endpoints|repos|requests|features|members)\b'
    ]
    metrics_found = []
    for pat in metric_patterns:
        matches = re.findall(pat, resume_text, flags=re.IGNORECASE)
        metrics_found.extend(matches)

    metrics_count = len(metrics_found)
    if metrics_count >= 5:
        metrics_score = 100
    elif metrics_count >= 3:
        metrics_score = 80
    elif metrics_count >= 1:
        metrics_score = 55
    else:
        metrics_score = 25

    # 3. Structure & Section Completeness (20% weight)
    sections_found = []
    for sec in STANDARD_SECTIONS:
        if re.search(r'(?i)\b' + sec + r'\b', resume_lower):
            sections_found.append(sec.capitalize())

    section_ratio = len(sections_found) / len(STANDARD_SECTIONS)
    structure_score = int(section_ratio * 100)

    # 4. Action Verbs Evaluation (15% weight)
    verbs_found = []
    for verb in POWER_ACTION_VERBS:
        if re.search(r'(?i)\b' + verb + r'\b', resume_lower):
            verbs_found.append(verb.capitalize())

    verb_count = len(verbs_found)
    if verb_count >= 8:
        verbs_score = 100
    elif verb_count >= 5:
        verbs_score = 85
    elif verb_count >= 3:
        verbs_score = 65
    else:
        verbs_score = 40

    # Overall Weighted Score (0-100)
    overall_score = int(
        (keyword_score * 0.40) +
        (metrics_score * 0.25) +
        (structure_score * 0.20) +
        (verbs_score * 0.15)
    )

    # Grade determination
    if overall_score >= 90:
        grade = "A+ (Excellent ATS Match)"
    elif overall_score >= 80:
        grade = "A (Strong Match)"
    elif overall_score >= 70:
        grade = "B (Good Match)"
    elif overall_score >= 55:
        grade = "C (Moderate Match - Needs Optimization)"
    else:
        grade = "D (Low Match - Substantial Skill/Keyword Gaps)"

    # Actionable checklist
    checklist = [
        {
            "category": "Keywords Match",
            "passed": keyword_score >= 70,
            "score": f"{len(matched_keywords)}/{len(keywords)} ({keyword_score}%)",
            "detail": f"Matched {len(matched_keywords)} target job competencies."
        },
        {
            "category": "Quantifiable Metrics",
            "passed": metrics_count >= 3,
            "score": f"{metrics_count} metrics found",
            "detail": "High impact resumes highlight percentages, scale, and numbers." if metrics_count >= 3 else "Add more measurable metrics and numbers."
        },
        {
            "category": "Section Completeness",
            "passed": len(sections_found) >= 4,
            "score": f"{len(sections_found)}/{len(STANDARD_SECTIONS)} sections",
            "detail": f"Found: {', '.join(sections_found)}"
        },
        {
            "category": "Power Action Verbs",
            "passed": verb_count >= 5,
            "score": f"{verb_count} action verbs",
            "detail": f"Strong verbs: {', '.join(verbs_found[:6])}..." if verbs_found else "Use stronger action verbs."
        }
    ]

    return {
        "overall_score": overall_score,
        "grade": grade,
        "breakdown": {
            "keyword_score": keyword_score,
            "metrics_score": metrics_score,
            "structure_score": structure_score,
            "verbs_score": verbs_score,
        },
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "metrics_found": list(set(metrics_found))[:10],
        "verbs_found": list(set(verbs_found)),
        "checklist": checklist,
    }


if __name__ == "__main__":
    sample_resume = """
    # Asif Karim
    SUMMARY: Frontend developer with 2+ years of experience. Optimized performance by 30%.
    SKILLS: JavaScript, React, Python, PHP, Laravel, AWS.
    EXPERIENCE:
    - Engineered dynamic web portals with Laravel and MySQL.
    - Accelerated page load times by 30%, boosting mobile engagement.
    - Delivered 5 hackathon prototypes with team finishes in top 3.
    EDUCATION: Carmel English School.
    PROJECTS:
    - Diabetic Retinopathy Detector with FastAPI on AWS EC2.
    """
    sample_job = "Looking for a Frontend Developer with React, JavaScript, AWS, Python, performance optimization, and strong engineering fundamentals."
    res = compute_ats_score(sample_resume, sample_job, ["React", "JavaScript", "AWS", "Python", "Docker", "FastAPI"])
    print("ATS Score:", res["overall_score"], res["grade"])
    print("Breakdown:", res["breakdown"])
