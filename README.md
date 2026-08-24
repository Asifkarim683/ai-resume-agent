# 🚀 AI Resume Matcher & Recruiter Outreach Agent

An autonomous, production-ready AI agent built with **LangGraph**, **Groq (Llama 3.3 70B)**, **FastAPI**, and **Streamlit**. It extracts candidate credentials from resume PDFs, scrapes live job postings, analyzes skill alignments/gaps, crafts ATS-tailored resumes and personalized recruiter outreach emails, and pauses execution at an interactive **Human-in-the-Loop (HITL)** approval gate.

---

## 🌟 Key Features

- **🦜 Stateful Multi-Node LangGraph Pipeline:** Orchestrates parsing, scraping, reasoning, structured generation, and approval with clean conditional error handling.
- **🛡️ Human-In-The-Loop Approval Gate:** Pauses graph execution at an interrupt node, allowing the candidate to review, approve, or iteratively request AI refinements before finalizing.
- **⚡ Groq Llama 3.3 70B with Guaranteed JSON Schema:** Eliminates fragile string delimiter parsing using Groq's native structured JSON mode (`response_format={"type": "json_object"}`) validated via **Pydantic**.
- **💾 Persistent Checkpointing (`SqliteSaver`):** Interrupted graph state survives server restarts, enabling reliable asynchronous review workflows.
- **🌐 Dual-Mode Deployment Ready:** Thin FastAPI REST backend + modern Streamlit frontend, containerized in a single Docker image for instant deployment.

---

## 🏗️ Architecture & Execution Flow

`mermaid
flowchart TD
    Start([Start Run]) --> Node1[1. parse_resume]
    Node1 -->|Success| Node2[2. scrape_job]
    Node1 -->|Error| ErrorNode[handle_error]
    
    Node2 -->|Success| Node3[3. analyze_gaps]
    Node2 -->|Error| ErrorNode
    
    Node3 --> Node4[4. generate_outputs]
    Node4 -->|Success| HITL[5. human_approval - Interrupt Gate]
    Node4 -->|Error| ErrorNode
    
    HITL -->|Approved| EndApproved([Completed & Export])
    HITL -->|Rejected with Feedback| Node4
    HITL -->|Rejected / Cancelled| EndCancelled([Cancelled])
    ErrorNode --> EndError([Terminated])
`

---

## 💬 Senior Engineer Interview Talking Points

1. **Why No RAG or Vector Database?**
   - *Rationale:* Each execution operates on exactly one resume PDF and one job description (~2,000–4,000 tokens combined). Both fit comfortably inside Llama 3.3's 128k context window. Adding RAG/vector embeddings would introduce needless complexity, latency, and failure modes without any technical benefit.
2. **Why Human-in-the-Loop (HITL)?**
   - *Rationale:* Resumes represent legal professional identity. Fully autonomous resume submission risks hallucinated claims or mismatched experience. The LangGraph interrupt gate guarantees human oversight while allowing the agent to iteratively refine based on feedback.
3. **Structured Output Evolution:**
   - *Progression:* Moved from fragile text-marker splitting (===RESUME===) to Groq native JSON mode with Pydantic validation, eliminating IndexError failure classes entirely.

---

## 🛠️ Tech Stack

- **Orchestration:** LangGraph, LangChain Core, langgraph-checkpoint-sqlite
- **LLM Provider:** Groq Cloud (llama-3.3-70b-versatile)
- **Backend API:** FastAPI, Uvicorn, Pydantic v2
- **Frontend UI:** Streamlit
- **PDF & Scraping:** PyPDF, BeautifulSoup4, Requests
- **Containerization:** Docker (Python 3.11-slim)

---

## 🚀 Quickstart & Local Setup

### 1. Prerequisites & Environment
Ensure you have Python 3.10+ and a [Groq API Key](https://console.groq.com/keys).

`ash
# Clone the repository
git clone https://github.com/Asifkarim683/ai-resume-agent.git
cd ai-resume-agent

# Create & activate virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
`

### 2. Configure Environment Variables
Create a .env file in the root directory:
`env
GROQ_API_KEY=gsk_your_groq_api_key_here
API_BASE_URL=http://localhost:8000
`

### 3. Launch the Application
Run both the FastAPI backend and Streamlit frontend in a single command:
`ash
python run_app.py
`
- **Streamlit Web UI:** [http://localhost:8501](http://localhost:8501)
- **FastAPI Interactive Docs (Swagger):** [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 📡 API Endpoints Overview

| Method | Endpoint | Description |
|---|---|---|
| GET | /api/health | Service health status and Groq key validation |
| POST | /api/analyze | Uploads resume PDF & job URL, triggers LangGraph up to HITL interrupt |
| POST | /api/approval | Submits human decision (pprove/eject with optional feedback) |
| GET | /api/state/{thread_id} | Fetches current snapshot state of a session |
| GET | /api/history | Fetches recent pipeline execution history |

---

## 🐳 Docker Deployment

### Run with Docker Locally:
`ash
# Build the Docker image
docker build -t ai-resume-agent .

# Run the container
docker run -p 8501:8501 -p 8000:8000 --env-file .env ai-resume-agent
`

### Deploy to Render / Railway / Fly.io:
1. Push your repository to GitHub.
2. In **Render** or **Railway**, create a new **Web Service** pointing to the repository.
3. Select **Docker** environment.
4. Add GROQ_API_KEY to Environment Variables.
5. Deploy!

---

## 📜 License
MIT License. Created by Asif Karim.
