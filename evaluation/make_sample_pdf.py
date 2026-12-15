"""
Generates an anonymized synthetic sample PDF resume using pure Python (no external PDF-write deps)
so clean-clone tests can verify PDF extraction without personal resumes in git.
"""
import os


def build_minimal_pdf(lines: list[str], output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    # Escape PDF literal string characters
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    content_ops = ["BT", "/F1 10 Tf", "50 750 Td", "14 TL"]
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

    with open(output_path, "wb") as f:
        f.write(pdf)


if __name__ == "__main__":
    sample_lines = [
        "ALEX RIVERA (Synthetic Sample Candidate)",
        "Email: alex.rivera.sample@example.com | GitHub: github.com/sample-candidate",
        "SUMMARY",
        "Computer Science graduate with 6 months of backend and full-stack internship experience",
        "building REST APIs with Python, FastAPI, React, and SQLite/PostgreSQL.",
        "SKILLS",
        "Languages: Python, JavaScript, TypeScript, SQL",
        "Frameworks: FastAPI, React, LangGraph, Pydantic, Streamlit, Docker",
        "EXPERIENCE",
        "Software Engineering Intern, Acme Web Systems (Jan 2026 - Jun 2026)",
        "- Built 4 FastAPI microservices and automated pytest checks, reaching 82% test coverage.",
        "- Reduced API p95 response latency by 24% through SQL query indexing and caching.",
        "- Collaborated in a 4-person agile team to ship a React dashboard for 120 internal users.",
        "PROJECTS",
        "DocQA Assistant (Python, FastAPI, Docker)",
        "- Implemented document chunking and citation checks across 200 test queries.",
        "EDUCATION",
        "B.Tech in Computer Science, Example Institute of Technology (2022 - 2026)",
    ]
    out = os.path.join(os.path.dirname(__file__), "samples", "sample_resume.pdf")
    build_minimal_pdf(sample_lines, out)
    print(f"Wrote synthetic sample PDF to {out}")
