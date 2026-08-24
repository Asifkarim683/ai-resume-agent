import io
import os
import json
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Set Streamlit page config
st.set_page_config(
    page_title="AI Resume & Outreach Agent",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern, portfolio-ready aesthetic
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #1E88E5, #7E57C2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #555;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .badge-container {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
        margin-bottom: 1.2rem;
    }
    .agent-badge {
        background-color: #f0f4f8;
        border: 1px solid #d0d7de;
        border-radius: 20px;
        padding: 4px 12px;
        font-size: 0.82rem;
        font-weight: 500;
        color: #1a73e8;
    }
    .step-box {
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
        border-left: 4px solid #1E88E5;
        background-color: #f8f9fa;
    }
    .approval-card {
        border: 2px solid #ffb74d;
        background-color: #fff8e1;
        border-radius: 10px;
        padding: 18px;
        margin: 15px 0;
    }
    .approved-card {
        border: 2px solid #66bb6a;
        background-color: #e8f5e9;
        border-radius: 10px;
        padding: 18px;
        margin: 15px 0;
    }
    .stDownloadButton button {
        background-color: #1E88E5 !important;
        color: white !important;
        border-radius: 6px !important;
    }
</style>
""", unsafe_allow_html=True)

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


def check_api_health():
    try:
        res = requests.get(f"{API_BASE_URL}/api/health", timeout=3)
        if res.status_code == 200:
            return res.json()
    except Exception:
        pass
    return None


# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ System Status")
    health = check_api_health()
    if health:
        st.success(f"🟢 **FastAPI Backend:** Connected ({API_BASE_URL})")
        if health.get("groq_configured"):
            st.info("⚡ **Groq LLM:** llama-3.3-70b-versatile (JSON Mode)")
        else:
            st.warning("⚠️ GROQ_API_KEY missing in .env")
    else:
        st.warning(f"🟡 **FastAPI:** Offline or unreachable at {API_BASE_URL}.\n*(Running via direct Graph engine)*")

    st.markdown("---")
    st.markdown("### 🧭 Agent Architecture")
    st.caption("""
    - **Framework:** LangGraph State Machine
    - **Checkpointer:** SqliteSaver (Persistent State)
    - **Structured Output:** Groq JSON Mode + Pydantic
    - **Safety:** Human-In-The-Loop Approval Gate
    """)

    st.markdown("---")
    st.markdown("### 💬 Interview Highlights")
    with st.expander("Why no RAG or Vector DB?"):
        st.caption(
            "Each execution processes exactly one resume and one job description. "
            "Both comfortably fit inside the context window (~8k tokens). Adding a vector DB "
            "would introduce architectural overhead without benefit."
        )
    with st.expander("Why Human-In-The-Loop (HITL)?"):
        st.caption(
            "Resumes represent legal & professional identity. An autonomous agent should never send "
            "or finalize unverified career claims. The interrupt gate gives users final authority "
            "and supports agentic revision on rejection."
        )
    with st.expander("Why Structured JSON vs String Markers?"):
        st.caption(
            "Delimiter splitting (===RESUME===) is prone to formatting deviations and IndexError. "
            "Upgrading to Groq JSON mode with Pydantic guarantees schema compliance."
        )

# Initialize Session State
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "current_result" not in st.session_state:
    st.session_state.current_result = None
if "is_running" not in st.session_state:
    st.session_state.is_running = False

# Main Header
st.markdown("<div class='main-header'>AI Resume Matcher & Outreach Agent</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub-header'>Autonomous LangGraph agent that analyzes candidate-job fit, optimizes ATS resumes, crafts custom outreach messages, and pauses for human verification.</div>",
    unsafe_allow_html=True
)

st.markdown("""
<div class="badge-container">
    <span class="agent-badge">🦜 LangGraph Workflow</span>
    <span class="agent-badge">⚡ Groq Llama-3.3-70B</span>
    <span class="agent-badge">🛡️ Human-in-the-Loop</span>
    <span class="agent-badge">💾 SQLite Persistent State</span>
    <span class="agent-badge">📋 ATS Structured Output</span>
</div>
""", unsafe_allow_html=True)

# Layout: Inputs in two columns
col1, col2 = st.columns([1, 1], gap="medium")

with col1:
    st.markdown("#### 1. Candidate Resume (PDF)")
    uploaded_file = st.file_uploader(
        "Upload Resume PDF",
        type=["pdf"],
        help="Upload your resume in PDF format (must contain selectable text).",
    )
    
    use_sample = st.checkbox("Or use bundled demo resume (my_resume.pdf)", value=(uploaded_file is None and os.path.exists("my_resume.pdf")))

with col2:
    st.markdown("#### 2. Target Job Posting")
    if "job_url_val" not in st.session_state:
        st.session_state.job_url_val = "https://www.python.org/jobs/8126/"

    job_url_input = st.text_input(
        "Job Posting URL",
        value=st.session_state.job_url_val,
        placeholder="https://www.python.org/jobs/... or any job posting URL",
        help="Provide a live job posting URL to scrape and analyze.",
    )
    
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("📌 Example 1: Software Engineer"):
            st.session_state.job_url_val = "https://www.python.org/jobs/8126/"
            st.rerun()
    with col_btn2:
        if st.button("📌 Example 2: Backend Dev"):
            st.session_state.job_url_val = "https://www.python.org/jobs/8125/"
            st.rerun()

# Execution Button
st.markdown("---")
analyze_col, reset_col = st.columns([4, 1])

with analyze_col:
    start_analysis = st.button("🚀 Analyze & Generate Tailored Application", type="primary", use_container_width=True)

with reset_col:
    if st.button("🔄 Reset Run", use_container_width=True):
        st.session_state.thread_id = None
        st.session_state.current_result = None
        st.rerun()


# Execution Handler
if start_analysis:
    if not uploaded_file and not use_sample:
        st.error("Please upload a resume PDF or select the bundled sample.")
    elif not job_url_input or not job_url_input.strip():
        st.error("Please enter a valid target job posting URL.")
    else:
        st.session_state.is_running = True
        status_container = st.status("🤖 Running AI Agent Workflow...", expanded=True)
        
        try:
            # Step 1: Extract PDF
            status_container.write("📄 **Node 1 [parse_resume]:** Extracting text from candidate resume...")
            file_bytes = None
            if uploaded_file:
                file_bytes = uploaded_file.getvalue()
            elif use_sample and os.path.exists("my_resume.pdf"):
                with open("my_resume.pdf", "rb") as f:
                    file_bytes = f.read()

            status_container.write("🌐 **Node 2 [scrape_job]:** Scraping and parsing job posting text...")
            status_container.write("🧠 **Node 3 [analyze_gaps]:** Running LLM skill-gap comparison...")
            status_container.write("✍️ **Node 4 [generate_outputs]:** Generating ATS-tailored resume and recruiter outreach...")

            # Use API if available, otherwise direct graph
            health = check_api_health()
            if health:
                files = {"file": ("resume.pdf", file_bytes, "application/pdf")} if file_bytes else None
                data = {"job_url": job_url_input.strip()}
                
                res = requests.post(f"{API_BASE_URL}/api/analyze", data=data, files=files, timeout=60)
                if res.status_code == 200:
                    result_data = res.json()
                    st.session_state.thread_id = result_data.get("thread_id")
                    st.session_state.current_result = result_data
                else:
                    st.error(f"Backend API Error: {res.text}")
            else:
                # Direct LangGraph fallback
                import uuid
                from graph import graph
                thread_id = f"session-{uuid.uuid4().hex[:8]}"
                st.session_state.thread_id = thread_id
                config = {"configurable": {"thread_id": thread_id}}
                
                result = graph.invoke({
                    "resume_bytes": file_bytes,
                    "job_url": job_url_input.strip(),
                    "iteration_count": 0,
                }, config=config)

                if "__interrupt__" in result:
                    interrupt_val = result["__interrupt__"][0].value
                    st.session_state.current_result = {
                        "thread_id": thread_id,
                        "status": "approval_required",
                        "iteration_count": interrupt_val.get("iteration_count", 1),
                        "ats_keywords": interrupt_val.get("ats_keywords", []),
                        "tailored_resume": interrupt_val.get("tailored_resume"),
                        "outreach_message": interrupt_val.get("outreach_message"),
                        "skill_gaps": interrupt_val.get("skill_gaps"),
                    }
                else:
                    st.session_state.current_result = {
                        "thread_id": thread_id,
                        "status": "completed",
                        "approved": result.get("approved"),
                        "iteration_count": result.get("iteration_count", 1),
                        "ats_keywords": result.get("ats_keywords", []),
                        "tailored_resume": result.get("tailored_resume"),
                        "outreach_message": result.get("outreach_message"),
                        "skill_gaps": result.get("skill_gaps"),
                        "error": result.get("error"),
                    }

            status_container.update(label="✅ Agent pipeline reached Human-in-the-Loop review gate!", state="complete", expanded=False)
            st.rerun()

        except Exception as e:
            status_container.update(label="❌ Workflow failed", state="error")
            st.error(f"Error during agent execution: {e}")


# Display Agent Output and Human-in-the-Loop Review
if st.session_state.current_result:
    res = st.session_state.current_result
    
    if res.get("error"):
        st.error(f"⚠️ Agent Stopped: {res['error']}")
    else:
        st.markdown("### 📊 Agent Intelligence Results")

        # ATS Keywords Badge Display
        keywords = res.get("ats_keywords") or []
        if keywords:
            st.markdown("#### 🎯 Extracted ATS Job Keywords & Competencies")
            keyword_html = " ".join([
                f"<span class='agent-badge' style='background:#e8eaf6; color:#283593; font-weight:600; margin-right:6px; margin-bottom:8px; display:inline-block;'>🏷️ {k}</span>"
                for k in keywords
            ])
            st.markdown(f"<div style='margin-bottom:14px;'>{keyword_html}</div>", unsafe_allow_html=True)
        
        # Skill Gaps Card
        with st.expander("🔍 **Skill-Gap & Matching Analysis (Recruiter View)**", expanded=True):
            st.markdown(res.get("skill_gaps", "No skill gap analysis available."))

        # Tailored Resume & Outreach Tabs
        tab_resume, tab_outreach = st.tabs(["📄 ATS-Tailored Resume (Markdown)", "✉️ Personalized Recruiter Outreach"])

        with tab_resume:
            tailored_resume = res.get("tailored_resume", "")
            
            # Subtabs for Formatted Document vs Raw Markdown
            subtab_preview, subtab_raw = st.tabs(["📑 Formatted Document Preview", "📝 Markdown Source Code"])
            
            with subtab_preview:
                with st.container(border=True):
                    st.markdown(tailored_resume)
            
            with subtab_raw:
                st.code(tailored_resume, language="markdown")
            
            resume_col1, resume_col2, resume_col3 = st.columns([1.5, 1.5, 3])
            with resume_col1:
                st.download_button(
                    label="💾 Download Resume (.md)",
                    data=tailored_resume,
                    file_name="tailored_resume.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with resume_col2:
                st.download_button(
                    label="💾 Download Plain Text (.txt)",
                    data=tailored_resume,
                    file_name="tailored_resume.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with resume_col3:
                st.caption(f"📏 Length: ~{len(tailored_resume.split())} words | Structured ATS Markdown")

        with tab_outreach:
            outreach_msg = res.get("outreach_message", "")
            
            with st.container(border=True):
                st.markdown(f"**Subject:** Application for Software Engineer • Asif Karim\n\n---\n\n{outreach_msg}")
            
            st.text_area("Copy Message", value=outreach_msg, height=120)
            
            outreach_col1, outreach_col2 = st.columns([1.5, 4])
            with outreach_col1:
                st.download_button(
                    label="💾 Download Email (.txt)",
                    data=outreach_msg,
                    file_name="outreach_message.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with outreach_col2:
                st.caption(f"📏 Length: ~{len(outreach_msg.split())} words | Ready to send via LinkedIn or Email")

        st.markdown("---")
        
        # Human-in-the-Loop Approval Section
        status_type = res.get("status")
        is_approved = res.get("approved")

        if status_type == "approval_required" or is_approved is None:
            st.markdown("""
            <div class="approval-card">
                <h4 style="margin:0 0 8px 0; color:#e65100;">🛡️ Human-In-The-Loop Approval Gate (Node 5)</h4>
                <p style="margin:0 0 12px 0; color:#333;">
                    The LangGraph workflow is currently paused. Please verify the accuracy of the tailored resume and outreach message before finalizing.
                </p>
            </div>
            """, unsafe_allow_html=True)

            action_col1, action_col2 = st.columns(2, gap="large")

            with action_col1:
                st.markdown("##### ✅ Option 1: Approve Application")
                st.caption("Marks the draft as final and finishes the workflow graph.")
                if st.button("👍 Approve & Finalize", type="primary", use_container_width=True):
                    with st.spinner("Submitting approval..."):
                        health = check_api_health()
                        if health:
                            approval_payload = {
                                "thread_id": st.session_state.thread_id,
                                "approved": True,
                            }
                            resp = requests.post(f"{API_BASE_URL}/api/approval", json=approval_payload, timeout=30)
                            if resp.status_code == 200:
                                st.session_state.current_result = resp.json()
                                st.success("Application successfully approved!")
                                st.rerun()
                        else:
                            from langgraph.types import Command
                            from graph import graph
                            cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
                            final_res = graph.invoke(Command(resume=True), config=cfg)
                            st.session_state.current_result = {
                                **st.session_state.current_result,
                                "status": "completed",
                                "approved": True,
                            }
                            st.rerun()

            with action_col2:
                st.markdown("##### 🔁 Option 2: Request Refinement")
                st.caption("Re-prompts the agent with your custom feedback (Iterative Loop).")
                feedback_text = st.text_input("Feedback / Adjustments:", placeholder="e.g., Emphasize leadership and cloud deployment skills...")
                
                if st.button("🔄 Refine with Feedback", use_container_width=True):
                    if not feedback_text.strip():
                        st.warning("Please enter feedback instructions for the agent.")
                    else:
                        with st.spinner("Agent refining draft based on feedback..."):
                            health = check_api_health()
                            if health:
                                approval_payload = {
                                    "thread_id": st.session_state.thread_id,
                                    "approved": False,
                                    "feedback": feedback_text.strip(),
                                }
                                resp = requests.post(f"{API_BASE_URL}/api/approval", json=approval_payload, timeout=45)
                                if resp.status_code == 200:
                                    st.session_state.current_result = resp.json()
                                    st.success(f"Generated revised draft (Iteration {st.session_state.current_result.get('iteration_count', 2)})!")
                                    st.rerun()
                            else:
                                from langgraph.types import Command
                                from graph import graph
                                cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
                                refined_res = graph.invoke(Command(resume={"approved": False, "feedback": feedback_text.strip()}), config=cfg)
                                if "__interrupt__" in refined_res:
                                    ival = refined_res["__interrupt__"][0].value
                                    st.session_state.current_result = {
                                        "thread_id": st.session_state.thread_id,
                                        "status": "approval_required",
                                        "iteration_count": ival.get("iteration_count", 2),
                                        "ats_keywords": ival.get("ats_keywords", []),
                                        "tailored_resume": ival.get("tailored_resume"),
                                        "outreach_message": ival.get("outreach_message"),
                                        "skill_gaps": ival.get("skill_gaps"),
                                    }
                                st.rerun()

        elif is_approved:
            st.markdown("""
            <div class="approved-card">
                <h4 style="margin:0 0 6px 0; color:#2e7d32;">🎉 Application Approved & Finalized!</h4>
                <p style="margin:0; color:#1b5e20;">
                    Workflow completed successfully. Your tailored ATS resume and outreach message are ready for submission.
                </p>
            </div>
            """, unsafe_allow_html=True)
            st.balloons()

# Footer
st.markdown("---")
st.caption("AI Resume & Outreach Agent • Built with LangGraph, Groq Llama 3.3, FastAPI & Streamlit.")
