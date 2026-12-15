# ResuForge AI (ai-resume-agent)

LangGraph-based resume tailoring, deterministic ATS scoring, hiring-manager screening analysis, and recruiter outreach application built with Python, FastAPI, Streamlit, Pydantic v2, and Groq.

## Features

1. **Multi-Node LangGraph Workflow (`graph.py`)**: Orchestrates PDF parsing (`parse_resume`), job URL scraping (`scrape_job`), skill-gap analysis plus baseline ATS scoring (`analyze_gaps`), tailored Markdown generation plus interviewer assessment (`generate_outputs`), and a Human-in-the-Loop approval gate (`human_approval`).
2. **Deterministic ATS Scoring Engine (`ats_checker.py`)**: Computes a 0-100 weighted score across keyword match density (40%), quantifiable metrics (25%), standard section completeness (20%), and power action verbs (15%).
3. **Tailored Markdown Resume and Outreach Generation (`generator.py`)**: Uses Groq JSON mode (`response_format={"type": "json_object"}`) validated with Pydantic (`TailoredOutput`) to produce ATS keywords, a GitHub-flavored Markdown resume, and a recruiter outreach draft. Supports `.md` and `.txt` downloads.
4. **Interviewer Assessment Module (`interviewer.py`)**: Prompts the LLM for a shortlist verdict, 6-second triage scan, 3 standout points, anticipated screening questions, and watchouts (`InterviewerAssessment` Pydantic schema). See the Results and Limitations sections for measured schema failure rates on this node.
5. **Persistent Checkpoints (`SqliteSaver`)**: Persists graph state in `data/checkpoints.db` (SQLite WAL mode) so interrupted runs can pause at `human_approval`, loop back to `generate_outputs` with user feedback (up to 3 revisions), or complete upon approval.
6. **Multi-Resume Batch Comparison (`app.py`)**: Allows uploading multiple PDF resumes and ranking them by `compute_ats_score` against a target job URL.
7. **REST API and Web UI (`api.py`, `app.py`, `run_app.py`)**: FastAPI backend on port 8000 and Streamlit UI on port 8501.

## Architecture

```mermaid
flowchart TD
    Start([Start]) --> Node1[1. parse_resume]
    Node1 -->|Success| Node2[2. scrape_job]
    Node1 -->|Error| ErrorNode[handle_error]
    Node2 -->|Success| Node3[3. analyze_gaps]
    Node2 -->|Error| ErrorNode
    Node3 --> Node4[4. generate_outputs]
    Node4 -->|Success| HITL[5. human_approval Interrupt]
    Node4 -->|Error| ErrorNode
    HITL -->|Approved| EndApproved([Completed])
    HITL -->|Rejected with Feedback| Node4
    HITL -->|Rejected without Feedback| EndCancelled([Ended])
    ErrorNode --> EndError([Terminated])
```

## Project Structure

```
ai-resume-agent/
├── agent_state.py          # TypedDict state definition for LangGraph
├── api.py                  # FastAPI endpoints and SQLite run history
├── app.py                  # Streamlit web frontend
├── ats_checker.py          # Deterministic 0-100 ATS scorer
├── generator.py            # Structured JSON resume/outreach generator
├── graph.py                # LangGraph workflow and SqliteSaver checkpointer
├── interviewer.py          # Hiring-manager review and screening questions
├── job_scraper.py          # BeautifulSoup HTML job posting scraper
├── reasoning.py            # Skill-gap analysis prompt
├── resume_parser.py        # PyPDF text extraction (file path or bytes)
├── run_app.py              # Dual-server launcher (FastAPI :8000, Streamlit :8501)
├── test_app.py             # Unit tests (8 tests)
├── test_e2e_ats.py         # End-to-end sample verification script
├── evaluation/             # Evaluation dataset, checkpoint tests, and raw results
├── .env.example            # Example environment configuration
├── Dockerfile              # Container build definition
├── LICENSE                 # MIT License
└── requirements.txt        # Python dependencies
```

## Setup and Local Run

### Prerequisites
- Python 3.10+ (evaluated on Python 3.13.5)
- A Groq API key (`GROQ_API_KEY`)

### Installation

```bash
git clone https://github.com/Asifkarim683/ai-resume-agent.git
cd ai-resume-agent
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
# source venv/bin/activate
pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` and set your key:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
API_BASE_URL=http://localhost:8000
```

Note: The code defaults to `openai/gpt-oss-120b` when `GROQ_MODEL` is unset. Previous documentation referenced `llama-3.3-70b-versatile`; as verified on 2026-12-15, Groq returns HTTP `404 model_not_found` for `llama-3.3-70b-versatile`. Active Groq models tested include `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, and `qwen/qwen3.8-27b`.

### Launch

```bash
python run_app.py
```

- Streamlit UI: `http://localhost:8501`
- FastAPI Swagger docs: `http://localhost:8000/docs`

### Unit and Sample Tests

```bash
python test_app.py
python test_e2e_ats.py
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service health check and Groq configuration flag |
| `POST` | `/api/analyze` | Parses resume, scrapes job URL, runs workflow to HITL interrupt |
| `POST` | `/api/approval` | Resumes interrupted thread with approval or revision feedback |
| `POST` | `/api/ats-check` | Computes standalone ATS score for a resume and job description |
| `POST` | `/api/interviewer-review` | Runs standalone `evaluate_as_interviewer` |
| `GET` | `/api/state/{thread_id}` | Reads current LangGraph state snapshot |
| `GET` | `/api/history` | Lists up to 50 recent runs from `data/history.db` |

## Docker

```bash
docker build -t ai-resume-agent .
docker run -p 8501:8501 -p 8000:8000 --env-file .env ai-resume-agent
```

Note: Docker build and container execution were not verified in the 2026-12-15 evaluation because Docker CLI / Docker Desktop is not installed on the evaluation host.

---

## Results

All metrics below were collected on 2026-12-15 on Windows 11 (12th Gen Intel Core i5-12450H, 12 logical CPUs, 16 GB RAM, Python 3.13.5, `langgraph==1.2.9`, `pydantic==2.13.4`, `groq==1.6.0`) against baseline commit `e9003f0dff6b3f96e9ffaf07053855dbd0bb727a`. Temperatures were fixed (`analyze_gaps=0.2`, `generate_outputs=0.3`, `interviewer=0.3`) with `seed=42`.

| Metric | Value | Sample Size | Date and Commit | Source File |
|---|---|---|---|---|
| Unit test suite (`test_app.py`) | 8 / 8 passed (0.125s local; 0.127s clean clone) | 8 tests | 2026-12-15 (`e9003f0`) | [unit_tests_output.txt](evaluation/results/unit_tests_output.txt) |
| Checkpoint pause / SQLite reload / feedback loop / approve | 4 / 4 steps passed (`live` on `qwen/qwen3.8-27b`; `mock` 0-call) | 1 thread each | 2026-12-15 (`e9003f0`) | [checkpoint_live.json](evaluation/results/checkpoint_live.json) |
| `parse_resume` schema-valid rate (`openai/gpt-oss-120b`) | 100.0% (30/30) | N=30 runs | 2026-12-15 (`e9003f0`) | [live_gpt_oss_120b_n30_r1_detailed.json](evaluation/results/live_gpt_oss_120b_n30_r1_detailed.json) |
| `analyze_gaps` schema-valid rate (`openai/gpt-oss-120b`) | 100.0% (30/30) | N=30 runs | 2026-12-15 (`e9003f0`) | [live_gpt_oss_120b_n30_r1_detailed.json](evaluation/results/live_gpt_oss_120b_n30_r1_detailed.json) |
| `generate_outputs` (`TailoredOutput`) schema-valid rate (`openai/gpt-oss-120b`) | 93.33% (28/30; 2 Groq 429 rate-limit failures) | N=30 runs | 2026-12-15 (`e9003f0`) | [live_gpt_oss_120b_n30_r1_detailed.json](evaluation/results/live_gpt_oss_120b_n30_r1_detailed.json) |
| `interviewer` (`InterviewerAssessment`) schema-valid rate (`openai/gpt-oss-120b`, unmasked) | 7.14% (2/28; 26 `ValidationError`s) | N=28 calls | 2026-12-15 (`e9003f0`) | [live_gpt_oss_120b_n30_r1_detailed.json](evaluation/results/live_gpt_oss_120b_n30_r1_detailed.json) |
| End-to-end 4-node pass rate without silent fallback (`openai/gpt-oss-120b`) | 6.67% (2/30; 93.33% failure rate) | N=30 runs | 2026-12-15 (`e9003f0`) | [live_gpt_oss_120b_n30_r1_detailed.json](evaluation/results/live_gpt_oss_120b_n30_r1_detailed.json) |
| `generate_outputs` schema-valid rate (`openai/gpt-oss-20b` / `qwen/qwen3.8-27b`) | 54.55% (12/22) / 87.50% (14/16) | N=22 / N=16 | 2026-12-15 (`e9003f0`) | [live_gpt_oss_20b_n10_r3_detailed.json](evaluation/results/live_gpt_oss_20b_n10_r3_detailed.json) |
| ATS overall score (before -> after, `openai/gpt-oss-120b`) | 60.0 (48-76) -> 74.04 (63-88), mean +14.04 | N=28 valid rewrites | 2026-12-15 (`e9003f0`) | [live_gpt_oss_120b_n30_r1_detailed.json](evaluation/results/live_gpt_oss_120b_n30_r1_detailed.json) |
| JD keyword coverage (before -> after, `openai/gpt-oss-120b`) | 67.86% -> 82.50% (+14.64 pp, range -10 to +40 pp) | N=28 valid rewrites | 2026-12-15 (`e9003f0`) | [live_gpt_oss_120b_n30_r1_detailed.json](evaluation/results/live_gpt_oss_120b_n30_r1_detailed.json) |
| Repeat variance across 3 repeats at fixed temp (`qwen/qwen3.8-27b`) | ATS score mean range 5.2 pts (max 16); keyword cov mean range 12.0 pp | N=5 pairs (>=2 valid repeats) | 2026-12-15 (`e9003f0`) | [live_qwen3_8_27b_n6_r3_detailed.json](evaluation/results/live_qwen3_8_27b_n6_r3_detailed.json) |
| Automated omitted-JD-skill insertion rate (`openai/gpt-oss-120b`) | 85.71% (24/28 runs added absent JD skills) | N=28 valid rewrites | 2026-12-15 (`e9003f0`) | [live_gpt_oss_120b_n30_r1_detailed.json](evaluation/results/live_gpt_oss_120b_n30_r1_detailed.json) |
| Manual fabricated-claim rate (`openai/gpt-oss-120b`) | 100.0% (12/12: 12 SKILL, 11 METRIC, 12 DUTY, 8 CRED) | N=12 stratified sample | 2026-12-15 (`e9003f0`) | [manual_fabrication_audit.json](evaluation/results/manual_fabrication_audit.json) |
| Latency excluding rate-limit pacing (`openai/gpt-oss-120b`, 3 LLM calls) | p50: 9.22 s, p95: 11.15 s, mean: 9.53 s (7.73-17.70 s) | N=28 3-call runs | 2026-12-15 (`e9003f0`) | [live_gpt_oss_120b_n30_r1_detailed.json](evaluation/results/live_gpt_oss_120b_n30_r1_detailed.json) |
| Tokens and approx. cost per run (`openai/gpt-oss-120b`) | 7,000.96 tokens (3,212.64 in / 3,788.32 out); ~$0.00375 on-demand ($0.00 Free Tier) | N=28 3-call runs | 2026-12-15 (`e9003f0`) | [live_gpt_oss_120b_n30_r1_detailed.json](evaluation/results/live_gpt_oss_120b_n30_r1_detailed.json) |
| API retry rate (`openai/gpt-oss-120b`) | 7.37% per call (7 retries / 95 calls; 0.2333 / run) | N=30 runs | 2026-12-15 (`e9003f0`) | [live_gpt_oss_120b_n30_r1_detailed.json](evaluation/results/live_gpt_oss_120b_n30_r1_detailed.json) |

### Reproduce Evaluation

```bash
# 1. Zero-cost offline mocked baseline (0 API calls; labeled MOCKED)
python evaluation/run_eval.py --mode mock --pairs 30 --repeats 3 --seed 42
python evaluation/test_checkpoints.py --mode mock

# 2. Live Groq evaluation (requires GROQ_API_KEY; ~90 calls for N=30, r=1)
# Note: Free-tier Groq accounts cap at 100 RPD and 8,000 TPM per model;
# running N=30 x 3 repeats (270 calls) on one model requires a paid Dev Tier key.
python evaluation/run_eval.py --mode live --model openai/gpt-oss-120b --pairs 30 --repeats 1 --seed 42
python evaluation/run_eval.py --mode live --model qwen/qwen3.8-27b --pairs 6 --repeats 3 --seed 42
python evaluation/test_checkpoints.py --mode live
```

### Test Data

`evaluation/dataset_30.json` contains **30 synthetic, anonymized resume and job description pairs** (`seed=42`, generated by `evaluation/dataset.py`) across 6 role families (5 pairs each): `python_backend`, `fullstack_js`, `ai_ml_engineer`, `java_spring`, `data_analyst`, and `devops_cloud`. Each synthetic resume uses fictional names/employers and intentionally omits 1-5 of the 10 target job keywords so baseline-vs-rewritten keyword coverage and omitted-skill fabrication can be measured without real personal data.

### Limitations

1. **Interviewer Node Schema Bug (`interviewer.py` / `graph.py`)**: `interviewer.py` omits the nested `InterviewQuestion` JSON field names (`intent`, `recommended_focus`) from its prompt, causing `InterviewerAssessment` Pydantic validation to fail on 26/28 calls (`openai/gpt-oss-120b`) and 100% of calls on `openai/gpt-oss-20b` and `qwen/qwen3.8-27b`. `graph.py` wraps this call in a `try/except` fallback returning hardcoded placeholder text, hiding the validation failure from end users.
2. **High Hallucination / Fabrication Rate in Rewrites**: Despite an explicit prompt rule against fabrication, asking `generator.py` to make every bullet quantifiable with bold percentages causes the model to invent unverified metrics (e.g., 99.8% uptime, 85-100% test coverage), add omitted skills (`85.71%` automated rate), invent phone numbers/Coursera/AWS certifications, and relocate academic projects into internship experience (`12/12` manually audited resumes). Human review at the HITL gate is therefore strictly necessary.
3. **Groq Model Availability and Free-Tier Quotas**: `llama-3.3-70b-versatile` returns `404 model_not_found`. Active free-tier models impose strict rate limits (`100` RPD and `8,000` TPM on `openai/gpt-oss-120b`; `200,000` TPD on `openai/gpt-oss-20b`; `1,000` OTPM on `qwen/qwen3.8-27b`), preventing `N=30 x 3` repeats (270 calls) on a single free-tier model in one day. `openai/gpt-oss-20b` also failed `7/22` `generate_outputs` calls with `400 json_validate_failed` due to reasoning token exhaustion.
4. **Mock Interview Scope**: `interviewer.py` outputs a static JSON list of screening questions rather than conducting a multi-turn interactive mock interview.
5. **External URL Fragility and Docker Unverified**: Hardcoded external job URLs (such as Python.org `#8126` and `#8125`) expire over time (`404 Not Found`), and `docker build`/`docker run` was not executed because Docker is not installed on the evaluation host.

## License

MIT License. See [LICENSE](LICENSE).
