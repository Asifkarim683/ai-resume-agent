<div align="center">

# ⚡ ResuForge AI — Autonomous ATS Optimization & Interviewer Studio

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg?logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Groq Llama 3.3](https://img.shields.io/badge/LLM-Groq%20Llama%203.3%2070B-f55036.svg)](https://groq.com/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**An autonomous, production-grade AI agent that checks ATS compliance, optimizes resumes using the STAR method to catch the interviewer's eye, simulates a Hiring Manager's 6-second scan, generates recruiter outreach, and enables multi-resume benchmarking with Human-in-the-Loop verification.**

[Features](#-key-features) • [Architecture](#-architecture--workflow) • [Design Decisions](#-senior-engineer-architectural-talking-points) • [Quickstart](#-quickstart--local-setup) • [API Docs](#-api-endpoints-overview) • [Docker](#-docker-deployment)

</div>

---

## 🌟 Key Features

### 1. 📊 Deterministic + Semantic ATS Scoring Engine
- **Weighted 0–100% Score Algorithm:**
  - 🎯 **Keyword Match Density (40%):** Matches required technologies, frameworks, and domain terms against the resume text.
  - 📈 **Quantifiable Impact & Metrics (25%):** Detects percentages (`-30% load time`), multipliers (`2x`), metrics (`10+ projects`), and revenue impact.
  - 📋 **ATS Section Structure (20%):** Validates standard ATS headers (`Summary`, `Experience`, `Skills`, `Education`, `Projects`).
  - ⚡ **Action Verb Power (15%):** Analyzes density of high-impact action verbs (*Architected, Engineered, Spearheaded, Accelerated*).
- **Before vs After Score Delta:** Displays live before-and-after optimization comparison (e.g. `Baseline: 45/100 ➔ Tailored: 88/100 (+43%)`).
- **Interactive Criteria Checklist:** Visual indicators for passed checks, warnings, and missing target keywords.

### 2. 💼 Professional Interviewer & Recruiter Persona
- **⏱️ 6-Second Executive Triage Scan:** Simulates the instant impression a senior engineering manager takes away in the first 6 seconds.
- **⭐ Top 3 Eye-Catching Standouts:** Isolates the top hooks and metrics that make the candidate pop from a stack of 100+ applicants.
- **🎯 Curated Interview Screening Questions:** 4–5 rigorous technical and behavioral questions tailored to the candidate's specific background vs the role, complete with:
  - *Interviewer's Hidden Intent* (what they are really assessing).
  - *Recommended Answer Focus* (how the candidate should frame their response).
- **Interviewer Watchouts & Probing Areas:** Proactively highlights potential gaps or ambiguities for interview preparation.

### 3. 📑 Multi-Resume Batch Comparison & Benchmarking
- Upload multiple candidate PDF resumes simultaneously.
- Ranks candidate resumes on a live **ATS Match Leaderboard** against the target job posting.
- Select and tailor any candidate resume with a single click.

### 4. 📄 Eye-Catching STAR-Method Markdown Tailoring
- Generates resumes in clean, professional **GitHub-flavored Markdown**.
- Experience and project bullet points strictly structured with the **STAR Method** (**Situation/Task ➔ Action Verb ➔ Measurable Result**).
- Applies bold visual anchors to key technologies and performance metrics for maximum human readability.
- Multi-format export: **💾 Download Resume (.md)** and **💾 Download Plain Text (.txt)**.

### 5. 🦜 Stateful LangGraph Pipeline with Persistent Checkpoints
- Multi-node state machine orchestrated via **LangGraph**.
- State persistence powered by **`SqliteSaver`** (`data/checkpoints.db`) with WAL journal mode.
- **Human-in-the-Loop (HITL) Interrupt Gate:** Pauses execution before finalization, allowing human review, instant approval, or agentic re-prompting with feedback on rejection.

### 6. ⚡ Groq Llama 3.3 70B with Guaranteed JSON Schema
- Native structured output (`response_format={"type": "json_object"}`) validated against **Pydantic v2** models.
- Eliminates fragile delimiter splitting (`===RESUME===`) and avoids `IndexError` failure classes entirely.

---

## 🏗️ Architecture & Workflow

```mermaid
flowchart TD
    Start([🚀 Start Run]) --> Node1[📄 1. parse_resume<br/>Extract text from PDF]
    Node1 -->|Success| Node2[🌐 2. scrape_job<br/>Scrape target job description]
    Node1 -->|Error| ErrorNode[⚠️ handle_error]
    
    Node2 -->|Success| Node3[📊 3. analyze_gaps<br/>Skill Gaps & Baseline ATS Score]
    Node2 -->|Error| ErrorNode
    
    Node3 --> Node4[✍️ 4. generate_outputs<br/>STAR Markdown Resume, ATS Score & Interviewer Review]
    Node4 -->|Success| HITL[🛡️ 5. human_approval<br/>LangGraph Interrupt Gate]
    Node4 -->|Error| ErrorNode
    
    HITL -->|👍 Approved| EndApproved([🎉 Application Finalized & Exportable])
    HITL -->|🔄 Rejected with Feedback| Node4
    HITL -->|❌ Rejected / Cancelled| EndCancelled([🛑 Cancelled])
    ErrorNode --> EndError([Terminated])
```

---

## 📂 Project Structure

```
ai-resume-agent/
├── ats_checker.py          # 📊 Deterministic + semantic ATS scoring engine (0-100 score)
├── interviewer.py          # 💼 Professional Interviewer Persona (6-sec scan & interview questions)
├── resume_parser.py        # 📄 PDF extraction with PyPDF (supports file path & raw bytes)
├── job_scraper.py          # 🌐 Job posting scraper with BeautifulSoup & realistic browser headers
├── reasoning.py            # 🔍 Recruiter-level skill-gap & competency analysis
├── generator.py            # ✍️ STAR-method Markdown resume & outreach generator (Groq JSON mode)
├── agent_state.py          # 🧠 LangGraph AgentState TypedDict definition
├── graph.py                # 🦜 LangGraph state machine with SqliteSaver checkpointer & HITL
├── api.py                  # 🚀 FastAPI backend endpoints (/api/analyze, /api/approval, /api/ats-check)
├── app.py                  # 💻 Modern Streamlit frontend UI with ATS Gauge & Interviewer Studio
├── run_app.py              # ⚡ Unified dual-server launcher (FastAPI :8000 & Streamlit :8501)
├── test_app.py             # 🧪 Unit test suite covering all modules & endpoints
├── test_e2e_ats.py         # 🔬 End-to-end test script for ATS scoring & Interviewer persona
├── data/                   # 💾 SQLite database directory (checkpoints.db & history.db)
├── Dockerfile              # 🐳 Production-ready container specification
├── requirements.txt        # 📦 Python dependency specifications
└── README.md               # 📖 Repository documentation
```

---

## 💬 Senior Engineer Architectural Talking Points

### 1. Why Deterministic + Semantic ATS Scoring?
> **Design Rationale:** Most commercial ATS platforms (Workday, Taleo, Greenhouse) rely on regex pattern matching and token indexing. Our ATS engine implements exact token and phrase boundary matching for keywords and quantifiable metrics, coupled with LLM semantic evaluation. This provides instant, objective grading alongside actionable recruiter feedback.

### 2. Why No RAG or Vector Database?
> **Design Rationale:** Each workflow execution processes exactly one candidate resume and one job description (~2,000–4,000 tokens combined). Both documents fit well within Llama 3.3's 128k context window. Introducing vector chunking, embedding generation, and vector retrieval would add unnecessary latency, operational costs, and retrieval error modes without any architectural benefit.

### 3. Why Human-In-The-Loop (HITL)?
> **Design Rationale:** Resumes represent legal identity and career credibility. An autonomous agent should never finalize or distribute unverified career claims. The LangGraph interrupt gate enforces human review while enabling a closed-loop iterative revision cycle when the candidate provides refinement feedback.

### 4. Why Native JSON Mode + Pydantic Over String Markers?
> **Design Rationale:** Traditional delimiter splitting (`===RESUME===`, `### OUTREACH ###`) is vulnerable to formatting deviations, LLM creativity, and `IndexError` runtime crashes. By enforcing Groq's native `response_format={"type": "json_object"}` and parsing directly into Pydantic models, we achieve guaranteed schema compliance and type safety.

---

## 🚀 Quickstart & Local Setup

### 1. Prerequisites
- Python 3.10 or higher
- A free [Groq API Key](https://console.groq.com/keys)

### 2. Clone and Setup Environment

```bash
# Clone the repository
git clone https://github.com/Asifkarim683/ai-resume-agent.git
cd ai-resume-agent

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Windows (Command Prompt):
.\venv\Scripts\activate.bat
# Linux / macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the root directory:

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
API_BASE_URL=http://localhost:8000
```

*(Supported Groq models: `openai/gpt-oss-120b`, `llama-3.3-70b-versatile`, `qwen/qwen3.6-27b`)*

### 4. Launch the Application

```bash
python run_app.py
```

- 🌐 **Streamlit Web Studio:** [http://localhost:8501](http://localhost:8501)
- 📚 **FastAPI Interactive Swagger Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🧪 Running Automated Tests

```bash
# Run unit tests
python test_app.py

# Run live end-to-end ATS and Interviewer persona verification
python test_e2e_ats.py
```

---

## 📡 API Endpoints Overview

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | System health check and Groq API configuration status |
| `POST` | `/api/analyze` | Scrapes job, calculates baseline ATS score, tailors resume, and pauses at HITL gate |
| `POST` | `/api/approval` | Resumes LangGraph workflow with approval or feedback refinement |
| `POST` | `/api/ats-check` | Standalone endpoint to compute 0–100% ATS score for any resume & job |
| `POST` | `/api/interviewer-review` | Standalone endpoint to generate hiring manager 6-sec scan and interview questions |
| `GET` | `/api/state/{thread_id}` | Retrieves snapshot state for an active session thread |
| `GET` | `/api/history` | Fetches recent application run history from SQLite database |

---

## 🐳 Docker Deployment

### Local Docker Run:

```bash
# Build Docker image
docker build -t ai-resume-agent .

# Run container with environment file
docker run -p 8501:8501 -p 8000:8000 --env-file .env ai-resume-agent
```

### Cloud Deployment (Render / Railway / Fly.io):
1. Push your repository to GitHub.
2. In **Render** or **Railway**, create a new **Web Service** pointing to your repository.
3. Choose **Docker** as the runtime environment.
4. Set `GROQ_API_KEY` in the service's Environment Variables.
5. Deploy!

---

## 📜 License

Distributed under the **MIT License**. See `LICENSE` for more information.

---

<div align="center">
Built with ❤️ by <b>Asif Karim</b> • Powered by <b>LangGraph</b>, <b>Groq</b>, <b>FastAPI</b> & <b>Streamlit</b>
</div>
