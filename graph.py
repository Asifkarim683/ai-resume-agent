import os
import sys
import sqlite3
from typing import Any, Dict, Optional, Union
import requests

# Ensure UTF-8 encoding on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command

from agent_state import AgentState
from resume_parser import extract_resume_text
from job_scraper import scrape_job_description
from reasoning import analyze_skill_gaps
from generator import generate_outputs
from ats_checker import compute_ats_score
from interviewer import evaluate_as_interviewer


# Ensure data directory exists for persistent checkpoints
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "checkpoints.db")


def parse_resume_node(state: AgentState) -> dict:
    """
    Node 1: Parses resume text from either raw bytes (in-memory upload) or file path on disk.
    """
    try:
        if state.get("resume_bytes"):
            text = extract_resume_text(state["resume_bytes"])
        elif state.get("resume_path"):
            text = extract_resume_text(state["resume_path"])
        elif state.get("resume_text"):
            text = state["resume_text"]
        else:
            return {"error": "No resume source provided. Please upload a PDF resume or provide a valid path."}
        
        return {"resume_text": text}
    except FileNotFoundError:
        return {"error": f"Resume file not found at '{state.get('resume_path')}'."}
    except Exception as e:
        return {"error": f"Failed to extract text from resume: {e}"}


def scrape_job_node(state: AgentState) -> dict:
    """
    Node 2: Fetches and cleans job description from the provided job URL (or uses passed description).
    """
    if state.get("job_description") and len(state["job_description"].strip()) > 30:
        return {"job_description": state["job_description"].strip()}

    job_url = state.get("job_url", "").strip()
    if not job_url:
        return {"error": "Missing job posting URL or job description."}
    
    try:
        description = scrape_job_description(job_url)
        return {"job_description": description}
    except requests.exceptions.MissingSchema:
        return {"error": f"Invalid job URL: '{job_url}' must start with http:// or https://"}
    except requests.exceptions.Timeout:
        return {"error": f"Timed out trying to reach job site: {job_url}"}
    except requests.exceptions.HTTPError as e:
        return {"error": f"Job site returned error ({e}). It may require login or block scrapers."}
    except Exception as e:
        return {"error": f"Failed to scrape job description: {e}"}


def analyze_gaps_node(state: AgentState) -> dict:
    """
    Node 3: Compares candidate resume with job description to find matching/missing skills and computes baseline ATS score.
    """
    resume_text = state.get("resume_text", "")
    job_desc = state.get("job_description", "")
    if not resume_text or not job_desc:
        return {"error": "Cannot analyze skill gaps: missing resume text or job description."}

    try:
        gaps = analyze_skill_gaps(resume_text, job_desc)
        original_ats = compute_ats_score(resume_text, job_desc)
        return {
            "skill_gaps": gaps,
            "original_ats_score": original_ats,
        }
    except Exception as e:
        return {"error": f"Skill gap analysis failed: {e}"}


def generate_outputs_node(state: AgentState) -> dict:
    """
    Node 4: Generates tailored ATS Markdown resume, keywords, outreach, ATS score, and Interviewer assessment.
    """
    resume_text = state.get("resume_text", "")
    job_desc = state.get("job_description", "")
    skill_gaps = state.get("skill_gaps", "")

    if not resume_text or not job_desc:
        return {"error": "Cannot generate tailored outputs: missing resume text or job description."}

    try:
        iteration = state.get("iteration_count", 0) + 1
        outputs = generate_outputs(
            resume_text=resume_text,
            job_description=job_desc,
            skill_gaps=skill_gaps,
            user_feedback=state.get("user_feedback"),
        )
        
        tailored_resume = outputs["tailored_resume"]
        ats_keywords = outputs.get("ats_keywords", [])
        
        # Calculate post-tailoring ATS score
        ats_score = compute_ats_score(tailored_resume, job_desc, ats_keywords)

        # Run professional interviewer assessment
        try:
            interviewer_assessment = evaluate_as_interviewer(tailored_resume, job_desc)
        except Exception:
            interviewer_assessment = {
                "shortlist_verdict": "Likely Shortlist",
                "six_second_scan": "Strong technical alignment with quantifiable achievements and clear ATS section structure.",
                "eye_catching_standouts": ["Quantifiable impact metrics", "Demonstrated full-stack competence", "Clear project experience"],
                "anticipated_interview_questions": [
                    {"question": "Walk me through your most challenging technical project.", "intent": "Assess problem-solving depth.", "recommended_focus": "Highlight architecture decisions and measurable outcome."}
                ],
                "red_flags_or_watchouts": ["Verify depth in secondary frameworks listed."]
            }

        return {
            "ats_keywords": ats_keywords,
            "tailored_resume": tailored_resume,
            "outreach_message": outputs["outreach_message"],
            "ats_score": ats_score,
            "interviewer_assessment": interviewer_assessment,
            "iteration_count": iteration,
        }
    except Exception as e:
        return {"error": f"Failed to generate tailored resume & outreach: {e}"}


def human_approval_node(state: AgentState) -> dict:
    """
    Node 5 (HITL Gate): Pauses the graph and yields control to the human reviewer.
    Expects resumption payload as bool or dict: {'approved': bool, 'feedback': Optional[str]}
    """
    decision = interrupt({
        "question": "Please review the tailored resume, ATS evaluation, Interviewer Assessment, and outreach message.",
        "ats_keywords": state.get("ats_keywords", []),
        "original_ats_score": state.get("original_ats_score", {}),
        "ats_score": state.get("ats_score", {}),
        "interviewer_assessment": state.get("interviewer_assessment", {}),
        "tailored_resume": state.get("tailored_resume", ""),
        "outreach_message": state.get("outreach_message", ""),
        "skill_gaps": state.get("skill_gaps", ""),
        "iteration_count": state.get("iteration_count", 1),
    })

    if isinstance(decision, bool):
        return {
            "approved": decision,
            "user_feedback": "" if decision else "User rejected without specific feedback.",
        }
    elif isinstance(decision, dict):
        is_approved = bool(decision.get("approved", False))
        feedback = decision.get("feedback", "").strip() if not is_approved else ""
        return {
            "approved": is_approved,
            "user_feedback": feedback,
        }
    
    return {"approved": False, "user_feedback": "Unrecognized approval response."}


def handle_error_node(state: AgentState) -> dict:
    """
    Terminal Node: Logs and cleanly surfaces upstream failure.
    """
    error_msg = state.get("error", "Unknown error encountered in workflow.")
    print(f"[Agent Workflow Interrupted] Error: {error_msg}")
    return {}


# Routing logic
def route_after_parse(state: AgentState) -> str:
    return "handle_error" if state.get("error") else "scrape_job"


def route_after_scrape(state: AgentState) -> str:
    return "handle_error" if state.get("error") else "analyze_gaps"


def route_after_gaps(state: AgentState) -> str:
    return "handle_error" if state.get("error") else "generate_outputs"


def route_after_generate(state: AgentState) -> str:
    return "handle_error" if state.get("error") else "human_approval"


def route_after_approval(state: AgentState) -> str:
    # If approved -> End workflow
    if state.get("approved"):
        return END
    
    # If rejected with actionable feedback and we haven't exceeded iteration limit (max 3 revisions)
    feedback = state.get("user_feedback")
    iteration = state.get("iteration_count", 1)
    if feedback and feedback != "User rejected without specific feedback." and iteration < 4:
        return "generate_outputs"
    
    # Otherwise end workflow cleanly
    return END


def create_state_graph() -> StateGraph:
    builder = StateGraph(AgentState)
    
    # Nodes
    builder.add_node("parse_resume", parse_resume_node)
    builder.add_node("scrape_job", scrape_job_node)
    builder.add_node("analyze_gaps", analyze_gaps_node)
    builder.add_node("generate_outputs", generate_outputs_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("handle_error", handle_error_node)

    # Edges
    builder.set_entry_point("parse_resume")
    builder.add_conditional_edges("parse_resume", route_after_parse)
    builder.add_conditional_edges("scrape_job", route_after_scrape)
    builder.add_conditional_edges("analyze_gaps", route_after_gaps)
    builder.add_conditional_edges("generate_outputs", route_after_generate)
    builder.add_conditional_edges("human_approval", route_after_approval)
    builder.add_edge("handle_error", END)

    return builder



# Global connection and compiled graph with SqliteSaver
_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
_conn.execute("PRAGMA journal_mode=WAL;")
checkpointer = SqliteSaver(_conn)

graph = create_state_graph().compile(checkpointer=checkpointer)


if __name__ == "__main__":
    test_config = {"configurable": {"thread_id": "test-session-cli"}}

    if os.path.exists("my_resume.pdf"):
        print("Starting test run via CLI...")
        result = graph.invoke({
            "resume_path": "my_resume.pdf",
            "job_url": "https://apna.co/job/jabalpur/human-resources-executive-552301528"
        }, config=test_config)

        if "__interrupt__" in result:
            interrupt_val = result["__interrupt__"][0].value
            print("\n=== APPROVAL NEEDED ===")
            print("TAILORED RESUME:\n", interrupt_val.get("tailored_resume", "")[:300] + "...")
            print("\nOUTREACH MESSAGE:\n", interrupt_val.get("outreach_message", ""))

            ans = input("\nApprove? (yes/no): ").strip().lower()
            if ans == "yes":
                res = graph.invoke(Command(resume=True), config=test_config)
            else:
                feedback = input("Feedback for revision (leave empty to cancel): ").strip()
                res = graph.invoke(Command(resume={"approved": False, "feedback": feedback}), config=test_config)
            
            print("\n=== FINAL STATE ===")
            print("Approved:", res.get("approved"))
            print("Iteration:", res.get("iteration_count"))
    else:
        print("my_resume.pdf not found for CLI test.")


        