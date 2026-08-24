import os
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from langgraph.types import Command
from pydantic import BaseModel, Field

from graph import DATA_DIR, DB_PATH, graph

load_dotenv()

# Setup SQLite run history table
HISTORY_DB = os.path.join(DATA_DIR, "history.db")


def init_history_db():
    conn = sqlite3.connect(HISTORY_DB)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            thread_id TEXT PRIMARY KEY,
            created_at TEXT,
            job_url TEXT,
            status TEXT,
            approved INTEGER,
            iteration_count INTEGER,
            tailored_resume TEXT,
            outreach_message TEXT,
            skill_gaps TEXT,
            error TEXT
        )
    """)
    conn.commit()
    conn.close()


init_history_db()


def save_or_update_history(
    thread_id: str,
    job_url: str = "",
    status: str = "running",
    approved: Optional[bool] = None,
    iteration_count: int = 1,
    tailored_resume: str = "",
    outreach_message: str = "",
    skill_gaps: str = "",
    error: str = "",
):
    conn = sqlite3.connect(HISTORY_DB)
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    cursor.execute("""
        INSERT INTO runs (thread_id, created_at, job_url, status, approved, iteration_count, tailored_resume, outreach_message, skill_gaps, error)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(thread_id) DO UPDATE SET
            job_url = CASE WHEN excluded.job_url != '' THEN excluded.job_url ELSE runs.job_url END,
            status = excluded.status,
            approved = excluded.approved,
            iteration_count = excluded.iteration_count,
            tailored_resume = CASE WHEN excluded.tailored_resume != '' THEN excluded.tailored_resume ELSE runs.tailored_resume END,
            outreach_message = CASE WHEN excluded.outreach_message != '' THEN excluded.outreach_message ELSE runs.outreach_message END,
            skill_gaps = CASE WHEN excluded.skill_gaps != '' THEN excluded.skill_gaps ELSE runs.skill_gaps END,
            error = excluded.error
    """, (
        thread_id, now, job_url, status,
        1 if approved is True else (0 if approved is False else None),
        iteration_count, tailored_resume, outreach_message, skill_gaps, error
    ))
    conn.commit()
    conn.close()


app = FastAPI(
    title="ResuForge AI — ATS Optimization & Interviewer Studio API",
    description="LangGraph-powered autonomous agent for ATS compliance scoring, recruiter-eye-catching STAR resume tailoring, hiring manager 6-second triage simulation, and human-in-the-loop approval.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ApprovalRequest(BaseModel):
    thread_id: str = Field(..., description="The session thread_id to resume")
    approved: bool = Field(..., description="True if human approves, False to reject/request revision")
    feedback: Optional[str] = Field(None, description="Optional refinement feedback if rejected")


from ats_checker import compute_ats_score
from interviewer import evaluate_as_interviewer
from resume_parser import extract_resume_text


class WorkflowResponse(BaseModel):
    thread_id: str
    status: str  # 'approval_required' | 'completed' | 'error'
    iteration_count: int = 1
    ats_keywords: Optional[List[str]] = None
    original_ats_score: Optional[Dict[str, Any]] = None
    ats_score: Optional[Dict[str, Any]] = None
    interviewer_assessment: Optional[Dict[str, Any]] = None
    skill_gaps: Optional[str] = None
    tailored_resume: Optional[str] = None
    outreach_message: Optional[str] = None
    approved: Optional[bool] = None
    error: Optional[str] = None


@app.get("/api/health", tags=["System"])
def health_check():
    groq_key_set = bool(os.getenv("GROQ_API_KEY"))
    return {
        "status": "healthy",
        "service": "ResuForge AI Studio",
        "version": "1.0.0",
        "groq_configured": groq_key_set,
        "database_connected": os.path.exists(DB_PATH),
    }


@app.post("/api/analyze", response_model=WorkflowResponse, tags=["Agent"])
async def run_analysis(
    job_url: str = Form(..., description="URL of the target job posting"),
    job_description: Optional[str] = Form(None, description="Optional raw text of job description"),
    file: Optional[UploadFile] = File(None, description="Candidate resume PDF file"),
    resume_text: Optional[str] = Form(None, description="Candidate raw resume text fallback"),
    thread_id: Optional[str] = Form(None, description="Optional custom thread ID"),
):
    if not file and not resume_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide either a resume PDF file or resume text."
        )

    current_thread_id = thread_id.strip() if thread_id else f"session-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": current_thread_id}}

    initial_state = {
        "job_url": job_url.strip(),
        "iteration_count": 0,
    }
    if job_description and job_description.strip():
        initial_state["job_description"] = job_description.strip()


    if file:
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
        initial_state["resume_bytes"] = file_bytes
    elif resume_text:
        initial_state["resume_text"] = resume_text.strip()

    save_or_update_history(
        thread_id=current_thread_id,
        job_url=job_url.strip(),
        status="running",
    )

    try:
        result = graph.invoke(initial_state, config=config)
    except Exception as e:
        save_or_update_history(
            thread_id=current_thread_id,
            status="error",
            error=str(e),
        )
        return WorkflowResponse(
            thread_id=current_thread_id,
            status="error",
            error=str(e),
        )

    # Check if workflow halted on error
    current_state = graph.get_state(config)
    state_values = current_state.values if current_state else {}

    if state_values.get("error"):
        save_or_update_history(
            thread_id=current_thread_id,
            status="error",
            error=state_values["error"],
        )
        return WorkflowResponse(
            thread_id=current_thread_id,
            status="error",
            error=state_values["error"],
        )

    # Check if graph paused at the human_approval interrupt gate
    if "__interrupt__" in result:
        interrupt_val = result["__interrupt__"][0].value
        save_or_update_history(
            thread_id=current_thread_id,
            status="approval_required",
            iteration_count=interrupt_val.get("iteration_count", 1),
            tailored_resume=interrupt_val.get("tailored_resume", ""),
            outreach_message=interrupt_val.get("outreach_message", ""),
            skill_gaps=interrupt_val.get("skill_gaps", ""),
        )
        return WorkflowResponse(
            thread_id=current_thread_id,
            status="approval_required",
            iteration_count=interrupt_val.get("iteration_count", 1),
            ats_keywords=interrupt_val.get("ats_keywords", []),
            original_ats_score=interrupt_val.get("original_ats_score"),
            ats_score=interrupt_val.get("ats_score"),
            interviewer_assessment=interrupt_val.get("interviewer_assessment"),
            tailored_resume=interrupt_val.get("tailored_resume"),
            outreach_message=interrupt_val.get("outreach_message"),
            skill_gaps=interrupt_val.get("skill_gaps"),
        )

    # Completed without interrupt
    save_or_update_history(
        thread_id=current_thread_id,
        status="completed",
        approved=state_values.get("approved"),
        iteration_count=state_values.get("iteration_count", 1),
        tailored_resume=state_values.get("tailored_resume", ""),
        outreach_message=state_values.get("outreach_message", ""),
        skill_gaps=state_values.get("skill_gaps", ""),
    )
    return WorkflowResponse(
        thread_id=current_thread_id,
        status="completed",
        iteration_count=state_values.get("iteration_count", 1),
        ats_keywords=state_values.get("ats_keywords", []),
        original_ats_score=state_values.get("original_ats_score"),
        ats_score=state_values.get("ats_score"),
        interviewer_assessment=state_values.get("interviewer_assessment"),
        tailored_resume=state_values.get("tailored_resume"),
        outreach_message=state_values.get("outreach_message"),
        skill_gaps=state_values.get("skill_gaps"),
        approved=state_values.get("approved"),
    )


@app.post("/api/approval", response_model=WorkflowResponse, tags=["Agent"])
def submit_approval(req: ApprovalRequest):
    config = {"configurable": {"thread_id": req.thread_id}}

    current_state = graph.get_state(config)
    if not current_state or not current_state.values:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No active session found for thread_id '{req.thread_id}'"
        )

    # If the user provides feedback with rejection, pass dict payload
    resume_payload = {
        "approved": req.approved,
        "feedback": req.feedback if not req.approved else "",
    }

    try:
        result = graph.invoke(Command(resume=resume_payload), config=config)
    except Exception as e:
        save_or_update_history(thread_id=req.thread_id, status="error", error=str(e))
        return WorkflowResponse(
            thread_id=req.thread_id,
            status="error",
            error=str(e),
        )

    # Check if a new iteration was triggered (re-prompting interrupt)
    if "__interrupt__" in result:
        interrupt_val = result["__interrupt__"][0].value
        save_or_update_history(
            thread_id=req.thread_id,
            status="approval_required",
            iteration_count=interrupt_val.get("iteration_count", 1),
            tailored_resume=interrupt_val.get("tailored_resume", ""),
            outreach_message=interrupt_val.get("outreach_message", ""),
            skill_gaps=interrupt_val.get("skill_gaps", ""),
        )
        return WorkflowResponse(
            thread_id=req.thread_id,
            status="approval_required",
            iteration_count=interrupt_val.get("iteration_count", 1),
            ats_keywords=interrupt_val.get("ats_keywords", []),
            original_ats_score=interrupt_val.get("original_ats_score"),
            ats_score=interrupt_val.get("ats_score"),
            interviewer_assessment=interrupt_val.get("interviewer_assessment"),
            tailored_resume=interrupt_val.get("tailored_resume"),
            outreach_message=interrupt_val.get("outreach_message"),
            skill_gaps=interrupt_val.get("skill_gaps"),
            approved=False,
        )

    latest_state = graph.get_state(config).values
    is_approved = latest_state.get("approved", req.approved)

    save_or_update_history(
        thread_id=req.thread_id,
        status="completed",
        approved=is_approved,
        iteration_count=latest_state.get("iteration_count", 1),
        tailored_resume=latest_state.get("tailored_resume", ""),
        outreach_message=latest_state.get("outreach_message", ""),
        skill_gaps=latest_state.get("skill_gaps", ""),
    )

    return WorkflowResponse(
        thread_id=req.thread_id,
        status="completed",
        iteration_count=latest_state.get("iteration_count", 1),
        ats_keywords=latest_state.get("ats_keywords", []),
        original_ats_score=latest_state.get("original_ats_score"),
        ats_score=latest_state.get("ats_score"),
        interviewer_assessment=latest_state.get("interviewer_assessment"),
        tailored_resume=latest_state.get("tailored_resume"),
        outreach_message=latest_state.get("outreach_message"),
        skill_gaps=latest_state.get("skill_gaps"),
        approved=is_approved,
    )


@app.post("/api/ats-check", tags=["ATS Checker"])
async def check_ats_endpoint(
    job_description: str = Form(..., description="Target job description"),
    file: Optional[UploadFile] = File(None, description="Resume PDF file"),
    resume_text: Optional[str] = Form(None, description="Raw resume text")
):
    if file:
        file_bytes = await file.read()
        extracted = extract_resume_text(file_bytes)
    elif resume_text:
        extracted = resume_text.strip()
    else:
        raise HTTPException(status_code=400, detail="Provide a resume PDF file or resume text.")

    score = compute_ats_score(extracted, job_description)
    return {"ats_score": score}


@app.post("/api/interviewer-review", tags=["Interviewer Persona"])
async def interviewer_review_endpoint(
    job_description: str = Form(...),
    file: Optional[UploadFile] = File(None),
    resume_text: Optional[str] = Form(None)
):
    if file:
        file_bytes = await file.read()
        extracted = extract_resume_text(file_bytes)
    elif resume_text:
        extracted = resume_text.strip()
    else:
        raise HTTPException(status_code=400, detail="Provide a resume PDF file or resume text.")

    review = evaluate_as_interviewer(extracted, job_description)
    return {"interviewer_assessment": review}


@app.get("/api/state/{thread_id}", tags=["Agent"])
def get_session_state(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    state_snap = graph.get_state(config)
    if not state_snap or not state_snap.values:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No state found for thread_id '{thread_id}'"
        )
    return {
        "thread_id": thread_id,
        "next": list(state_snap.next),
        "values": {
            k: v for k, v in state_snap.values.items()
            if k not in ["resume_bytes", "resume_text", "job_description"]
        },
        "has_interrupt": len(state_snap.tasks) > 0 and any(t.interrupts for t in state_snap.tasks),
    }


@app.get("/api/history", tags=["History"])
def get_runs_history():
    conn = sqlite3.connect(HISTORY_DB)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT thread_id, created_at, job_url, status, approved, iteration_count, error
        FROM runs
        ORDER BY created_at DESC
        LIMIT 50
    """)
    rows = cursor.fetchall()
    conn.close()

    history = []
    for r in rows:
        history.append({
            "thread_id": r[0],
            "created_at": r[1],
            "job_url": r[2],
            "status": r[3],
            "approved": bool(r[4]) if r[4] is not None else None,
            "iteration_count": r[5],
            "error": r[6],
        })
    return {"history": history}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
