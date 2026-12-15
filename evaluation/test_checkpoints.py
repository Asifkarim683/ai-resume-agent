"""
Verifies LangGraph end-to-end graph execution, SqliteSaver checkpoint pause/resume,
persistent reload across SQLite reconnection, and reject-with-feedback revision loop.

Supports:
  --mode mock  (deterministic offline LLM stubs, 0 API calls; labeled MOCKED)
  --mode live  (real Groq API calls using GROQ_MODEL, ~5 calls)
"""
import argparse
import json
import os
import sqlite3
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from unittest.mock import patch

# Allow running from repo root or evaluation/
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
import graph as graph_module
from evaluation.dataset import build_minimal_pdf_bytes


SAMPLE_RESUME_TEXT = (
    "Alex Rivera\n"
    "Email: alex.rivera@example.com\n"
    "SUMMARY\n"
    "Junior Python engineer with FastAPI and SQL experience.\n"
    "SKILLS\n"
    "Python, FastAPI, SQL, Git\n"
    "EXPERIENCE\n"
    "Intern, Northstar Digital (Jan 2026 - May 2026)\n"
    "- Built REST APIs with FastAPI and reduced latency by 20%.\n"
    "EDUCATION\n"
    "B.Tech Computer Science, Example State University (2026)\n"
)

SAMPLE_JD = (
    "Junior Python Backend Engineer\n"
    "Requirements: Python, FastAPI, PostgreSQL, Docker, pytest, REST APIs.\n"
)


def run_checkpoint_test(mode: str) -> dict:
    temp_dir = tempfile.mkdtemp(prefix="resuforge_ckpt_")
    db_file = os.path.join(temp_dir, "test_checkpoints.db")
    thread_id = f"eval-ckpt-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    pdf_bytes = build_minimal_pdf_bytes(SAMPLE_RESUME_TEXT)

    def _build_compiled_graph():
        conn = sqlite3.connect(db_file, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        saver = SqliteSaver(conn)
        compiled = graph_module.create_state_graph().compile(checkpointer=saver)
        return conn, compiled

    # Optional mock stubs for zero-cost CI mode
    call_counter = {"gaps": 0, "gen": 0, "interviewer": 0}

    def mock_gaps(resume_text, job_description):
        call_counter["gaps"] += 1
        return "### 1. MATCHING SKILLS & EXPERIENCES\n- Python, FastAPI\n### 2. MISSING OR UNDER-REPRESENTED SKILLS\n- Docker, PostgreSQL\n### 3. STRATEGIC REFRAMING SUGGESTIONS\n- Highlight REST API latency metrics."

    def mock_gen(resume_text, job_description, skill_gaps, user_feedback=None):
        call_counter["gen"] += 1
        suffix = f" [Refined per feedback: {user_feedback}]" if user_feedback else ""
        return {
            "ats_keywords": ["Python", "FastAPI", "REST APIs", "SQL", "Git"],
            "tailored_resume": (
                "# Alex Rivera\n## PROFESSIONAL SUMMARY\nPython & FastAPI developer." + suffix +
                "\n## TECHNICAL SKILLS\n**Languages:** Python, SQL\n## PROFESSIONAL EXPERIENCE\n- **Engineered** FastAPI REST APIs reducing latency by **20%**.\n## EDUCATION & CERTIFICATIONS\nB.Tech CS"
            ),
            "outreach_message": "Hi Hiring Manager, I built FastAPI REST APIs reducing latency by 20%." + suffix,
        }

    def mock_interviewer(resume_text, job_description):
        call_counter["interviewer"] += 1
        return {
            "shortlist_verdict": "Likely Shortlist",
            "six_second_scan": "Solid FastAPI intern project with a 20% latency reduction.",
            "eye_catching_standouts": ["20% latency reduction", "FastAPI REST APIs", "B.Tech CS"],
            "anticipated_interview_questions": [
                {"question": "How did you measure the 20% latency drop?", "intent": "Verify metric.", "recommended_focus": "Profiling and SQL indexing."}
            ],
            "red_flags_or_watchouts": ["Missing Docker and PostgreSQL production depth."],
        }

    patches = []
    if mode == "mock":
        patches = [
            patch.object(graph_module, "analyze_skill_gaps", side_effect=mock_gaps),
            patch.object(graph_module, "generate_outputs", side_effect=mock_gen),
            patch.object(graph_module, "evaluate_as_interviewer", side_effect=mock_interviewer),
        ]
        for p in patches:
            p.start()

    results = {
        "mode": mode,
        "model": "MOCKED_OFFLINE" if mode == "mock" else os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "thread_id": thread_id,
        "steps": {},
    }

    try:
        # Step 1: Invoke graph until HITL interrupt
        conn1, g1 = _build_compiled_graph()
        res1 = g1.invoke(
            {
                "resume_bytes": pdf_bytes,
                "job_url": "https://example.invalid/job",
                "job_description": SAMPLE_JD,
                "iteration_count": 0,
            },
            config=config,
        )
        snap1 = g1.get_state(config)
        paused_ok = "__interrupt__" in res1 and "human_approval" in list(snap1.next)
        results["steps"]["pause_at_interrupt"] = {
            "passed": paused_ok,
            "next_nodes": list(snap1.next),
            "iteration_count": snap1.values.get("iteration_count"),
            "has_tailored_resume": bool(snap1.values.get("tailored_resume")),
            "has_ats_score": bool(snap1.values.get("ats_score")),
            "has_interviewer_assessment": bool(snap1.values.get("interviewer_assessment")),
        }
        conn1.close()

        # Step 2: Reconnect new SQLite connection & compiled graph (simulates server restart)
        # Reject with feedback -> should loop back to generate_outputs and pause again at iteration 2
        conn2, g2 = _build_compiled_graph()
        snap_reloaded = g2.get_state(config)
        reloaded_ok = (
            snap_reloaded.values.get("tailored_resume") == snap1.values.get("tailored_resume")
            and "human_approval" in list(snap_reloaded.next)
        )
        results["steps"]["reload_from_sqlite_after_close"] = {"passed": reloaded_ok}

        feedback_text = "Emphasize FastAPI latency metric in the summary."
        res2 = g2.invoke(
            Command(resume={"approved": False, "feedback": feedback_text}),
            config=config,
        )
        snap2 = g2.get_state(config)
        feedback_loop_ok = (
            "__interrupt__" in res2
            and snap2.values.get("iteration_count") == 2
            and "human_approval" in list(snap2.next)
        )
        results["steps"]["reject_with_feedback_loop"] = {
            "passed": feedback_loop_ok,
            "iteration_count": snap2.values.get("iteration_count"),
            "next_nodes": list(snap2.next),
        }
        conn2.close()

        # Step 3: Reconnect again & Approve -> should complete cleanly (next == ())
        conn3, g3 = _build_compiled_graph()
        res3 = g3.invoke(Command(resume={"approved": True, "feedback": ""}), config=config)
        snap3 = g3.get_state(config)
        approve_ok = (
            "__interrupt__" not in res3
            and snap3.values.get("approved") is True
            and len(snap3.next) == 0
        )
        results["steps"]["approve_and_complete"] = {
            "passed": approve_ok,
            "approved": snap3.values.get("approved"),
            "final_next": list(snap3.next),
            "final_iteration_count": snap3.values.get("iteration_count"),
        }
        conn3.close()

        results["all_passed"] = all(v["passed"] for v in results["steps"].values())
        if mode == "mock":
            results["mock_llm_calls"] = call_counter

    finally:
        for p in patches:
            p.stop()

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out_data = run_checkpoint_test(args.mode)
    out_path = args.out or os.path.join(REPO_ROOT, "evaluation", "results", f"checkpoint_{args.mode}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print(json.dumps(out_data, indent=2))
    if not out_data.get("all_passed"):
        sys.exit(1)
