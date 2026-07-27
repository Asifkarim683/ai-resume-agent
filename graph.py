from langgraph.graph import StateGraph, END
from agent_state import AgentState
from resume_parser import extract_resume_text
from job_scraper import scrape_job_description
from reasoning import analyze_skill_gaps
from generator import generate_outputs


def parse_resume_node(state: AgentState) -> dict:
    text = extract_resume_text(state["resume_path"])
    return {"resume_text": text}


def scrape_job_node(state: AgentState) -> dict:
    description = scrape_job_description(state["job_url"])
    return {"job_description": description}


def analyze_gaps_node(state: AgentState) -> dict:
    gaps = analyze_skill_gaps(state["resume_text"], state["job_description"])
    return {"skill_gaps": gaps}


def generate_outputs_node(state: AgentState) -> dict:
    """
    Node 4: Generates the tailored resume and outreach message.
    """
    outputs = generate_outputs(
        state["resume_text"], state["job_description"], state["skill_gaps"]
    )
    return outputs  # already a dict with tailored_resume + outreach_message keys


builder = StateGraph(AgentState)
builder.add_node("parse_resume", parse_resume_node)
builder.add_node("scrape_job", scrape_job_node)
builder.add_node("analyze_gaps", analyze_gaps_node)
builder.add_node("generate_outputs", generate_outputs_node)

builder.set_entry_point("parse_resume")
builder.add_edge("parse_resume", "scrape_job")
builder.add_edge("scrape_job", "analyze_gaps")
builder.add_edge("analyze_gaps", "generate_outputs")
builder.add_edge("generate_outputs", END)

graph = builder.compile()


if __name__ == "__main__":
    result = graph.invoke({
        "resume_path": "my_resume.pdf",
        "job_url": "https://www.hirist.tech/j/detect-technologies-web-design-and-development-engineer-1654876?ref=cl_br_prm&pref=google&jobPos=1"
    })
    print("=== TAILORED RESUME ===")
    print(result["tailored_resume"])
    print("\n=== OUTREACH MESSAGE ===")
    print(result["outreach_message"])