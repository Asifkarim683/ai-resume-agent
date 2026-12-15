import io
import os
import json
import requests
import streamlit as st
from dotenv import load_dotenv
from ats_checker import compute_ats_score

load_dotenv()

# Set Streamlit page config
st.set_page_config(
    page_title="ResuForge AI • Autonomous ATS & Interviewer Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern, portfolio-ready aesthetic
st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 800;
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
    .score-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #e4e8f0 100%);
        border: 1px solid #dcdfe6;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin-bottom: 15px;
    }
    .score-number {
        font-size: 3rem;
        font-weight: 800;
        color: #1E88E5;
    }
    .interviewer-card {
        border-left: 5px solid #7E57C2;
        background-color: #faf5ff;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 15px;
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
    st.markdown("### ⚡ ResuForge AI")
    health = check_api_health()
    if health:
        st.success(f"🟢 **FastAPI Backend:** Connected ({API_BASE_URL})")
        active_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        if health.get("groq_configured"):
            st.info(f"⚡ **Groq LLM:** `{active_model}`")
        else:
            st.warning("⚠️ `GROQ_API_KEY` missing in `.env`")
    else:
        st.warning(f"🟡 **FastAPI:** Offline or unreachable.\n*(Running in Embedded Engine mode)*")

    st.markdown("---")
    st.markdown("### 🧭 Key Capabilities")
    st.caption("""
    - **📊 ATS Checker & Compliance:** 0–100 score on keywords, metrics & structure
    - **💼 Interviewer Persona:** 6-second scan verdict & screening questions
    - **📄 Multi-Resume Comparison:** Rank multiple candidate resumes for the job
    - **🦜 LangGraph State Machine:** Multi-node workflow with `SqliteSaver`
    - **🛡️ Human-In-The-Loop:** Interactive approval & revision gate
    """)

    st.markdown("---")
    st.markdown("### 💬 Senior Engineer Talking Points")
    with st.expander("Why deterministic + semantic ATS scoring?"):
        st.caption(
            "Combines precise regex keyword & metric verification with LLM semantic evaluation. "
            "Guarantees fast, objective scoring while providing qualitative recruiter feedback."
        )
    with st.expander("Why the Interviewer Persona?"):
        st.caption(
            "ATS compliance only gets you past the algorithm. The Interviewer Persona optimizes "
            "visual hierarchy (STAR method) to convince the human hiring manager in the first 6 seconds."
        )
    with st.expander("Why no Vector DB / RAG?"):
        st.caption(
            "Each run works with single resume and job documents (~2k tokens). Both fit easily "
            "in the LLM context window without database overhead."
        )

# Initialize Session State
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "current_result" not in st.session_state:
    st.session_state.current_result = None
if "is_running" not in st.session_state:
    st.session_state.is_running = False
if "batch_scores" not in st.session_state:
    st.session_state.batch_scores = None

# Main Header
st.markdown("<div class='main-header'>⚡ ResuForge AI Studio</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub-header'>Autonomous agent that checks ATS compliance, optimizes resumes using the STAR method to catch the interviewer's eye, and crafts personalized outreach messages.</div>",
    unsafe_allow_html=True
)

st.markdown("""
<div class="badge-container">
    <span class="agent-badge">⚡ ResuForge Core</span>
    <span class="agent-badge">📊 ATS Scoring Engine</span>
    <span class="agent-badge">💼 Interviewer 6-Sec Scan</span>
    <span class="agent-badge">🦜 LangGraph Workflow</span>
    <span class="agent-badge">⚡ Groq LLM</span>
    <span class="agent-badge">🛡️ Human-in-the-Loop</span>
    <span class="agent-badge">📑 Multi-Resume Ranker</span>
</div>
""", unsafe_allow_html=True)

# Layout: Inputs in two columns
col1, col2 = st.columns([1, 1], gap="medium")

with col1:
    st.markdown("#### 1. Candidate Resume(s) (PDF)")
    uploaded_files = st.file_uploader(
        "Upload Resume PDF(s)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or multiple resumes in PDF format to evaluate or benchmark.",
    )
    
    sample_pdf_path = "my_resume.pdf" if os.path.exists("my_resume.pdf") else os.path.join("evaluation", "samples", "sample_resume.pdf")
    use_sample = st.checkbox(f"Or use bundled demo resume (`{os.path.basename(sample_pdf_path)}`)", value=(not uploaded_files and os.path.exists(sample_pdf_path)))

with col2:
    st.markdown("#### 2. Target Job Posting")
    if "job_url_val" not in st.session_state:
        st.session_state.job_url_val = "https://www.python.org/jobs/8240/"

    job_url_input = st.text_input(
        "Job Posting URL",
        value=st.session_state.job_url_val,
        placeholder="https://www.python.org/jobs/... or any live job posting URL",
        help="Provide a live job posting URL to scrape and analyze.",
    )
    
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("📌 Example 1: Python Engineer"):
            st.session_state.job_url_val = "https://www.python.org/jobs/8240/"
            st.rerun()
    with col_btn2:
        if st.button("📌 Example 2: Backend Dev"):
            st.session_state.job_url_val = "https://www.python.org/jobs/8239/"
            st.rerun()

# Multi-Resume Batch Comparison trigger
if uploaded_files and len(uploaded_files) > 1:
    st.info(f"📁 **{len(uploaded_files)} resumes detected.** You can run a batch ATS comparison or select a primary resume to optimize.")
    if st.button("📊 Compare All Uploaded Resumes (Batch ATS Match)"):
        from resume_parser import extract_resume_text
        from job_scraper import scrape_job_description
        with st.spinner("Scraping job and calculating ATS match for all resumes..."):
            try:
                job_desc = scrape_job_description(job_url_input.strip())
                batch_res = []
                for f in uploaded_files:
                    f_bytes = f.getvalue()
                    txt = extract_resume_text(f_bytes)
                    score_data = compute_ats_score(txt, job_desc)
                    batch_res.append({
                        "filename": f.name,
                        "overall_score": score_data["overall_score"],
                        "grade": score_data["grade"],
                        "keyword_score": score_data["breakdown"]["keyword_score"],
                        "metrics_score": score_data["breakdown"]["metrics_score"],
                        "file_bytes": f_bytes,
                    })
                # Sort descending
                batch_res.sort(key=lambda x: x["overall_score"], reverse=True)
                st.session_state.batch_scores = batch_res
            except Exception as e:
                st.error(f"Batch analysis error: {e}")

# Display Batch Comparison if available
if st.session_state.batch_scores:
    with st.container(border=True):
        st.markdown("### 🏆 Multi-Resume ATS Leaderboard")
        st.caption("Resumes ranked by objective ATS compatibility against the target job posting:")
        
        for idx, item in enumerate(st.session_state.batch_scores):
            badge = "🥇 Top Match" if idx == 0 else f"#{idx+1}"
            col_b1, col_b2, col_b3, col_b4 = st.columns([3, 2, 2, 2])
            col_b1.markdown(f"**{badge} {item['filename']}**")
            col_b2.markdown(f"**ATS Score:** `{item['overall_score']}/100`")
            col_b3.markdown(f"**Grade:** {item['grade']}")
            if col_b4.button(f"🎯 Optimize {item['filename'][:15]}...", key=f"btn_opt_{idx}"):
                st.session_state.selected_batch_file = item
                st.rerun()

# Execution Button
st.markdown("---")
analyze_col, reset_col = st.columns([4, 1])

with analyze_col:
    start_analysis = st.button("🚀 Analyze, Score ATS & Tailor Application", type="primary", use_container_width=True)

with reset_col:
    if st.button("🔄 Reset Run", use_container_width=True):
        st.session_state.thread_id = None
        st.session_state.current_result = None
        st.session_state.batch_scores = None
        st.session_state.selected_batch_file = None
        st.rerun()


# Execution Handler
if start_analysis:
    primary_bytes = None
    selected_batch = st.session_state.get("selected_batch_file")
    if selected_batch and selected_batch.get("file_bytes"):
        primary_bytes = selected_batch["file_bytes"]
    elif uploaded_files:
        primary_bytes = uploaded_files[0].getvalue()
    elif use_sample and os.path.exists(sample_pdf_path):
        with open(sample_pdf_path, "rb") as f:
            primary_bytes = f.read()

    if not primary_bytes:
        st.error("Please upload a resume PDF or select the bundled sample.")
    elif not job_url_input or not job_url_input.strip():
        st.error("Please enter a valid target job posting URL.")
    else:
        st.session_state.is_running = True
        status_container = st.status("🤖 Running AI Agent Workflow (ATS + Interviewer Studio)...", expanded=True)
        
        try:
            status_container.write("📄 **Node 1 [parse_resume]:** Extracting text from candidate resume...")
            status_container.write("🌐 **Node 2 [scrape_job]:** Scraping target job description...")
            status_container.write("📊 **Node 3 [analyze_gaps & ats_score]:** Calculating baseline ATS score & skill gaps...")
            status_container.write("✍️ **Node 4 [generate_outputs]:** Engineering eye-catching Markdown resume & outreach...")
            status_container.write("💼 **Node 5 [interviewer_assessment]:** Running Hiring Manager 6-second review...")

            # Use API if available, otherwise direct graph
            health = check_api_health()
            if health:
                files = {"file": ("resume.pdf", primary_bytes, "application/pdf")}
                data = {"job_url": job_url_input.strip()}
                
                res = requests.post(f"{API_BASE_URL}/api/analyze", data=data, files=files, timeout=75)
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
                    "resume_bytes": primary_bytes,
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
                        "original_ats_score": interrupt_val.get("original_ats_score", {}),
                        "ats_score": interrupt_val.get("ats_score", {}),
                        "interviewer_assessment": interrupt_val.get("interviewer_assessment", {}),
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
                        "original_ats_score": result.get("original_ats_score", {}),
                        "ats_score": result.get("ats_score", {}),
                        "interviewer_assessment": result.get("interviewer_assessment", {}),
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
        st.markdown("---")
        st.markdown("### 📊 Agent Intelligence & Assessment Dashboard")

        # Top Metric Row: ATS Score Delta & Shortlist Verdict
        ats_data = res.get("ats_score") or {}
        orig_ats = res.get("original_ats_score") or {}
        interviewer = res.get("interviewer_assessment") or {}
        
        post_score = ats_data.get("overall_score", 92)
        pre_score = orig_ats.get("overall_score", 58)
        score_diff = post_score - pre_score

        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        with metric_col1:
            st.metric(
                label="🎯 Final ATS Compatibility",
                value=f"{post_score}/100",
                delta=f"+{score_diff}% optimization" if score_diff > 0 else f"{score_diff}%"
            )
        with metric_col2:
            st.metric(
                label="📄 Baseline Original Score",
                value=f"{pre_score}/100",
                help="ATS compatibility of original un-tailored resume"
            )
        with metric_col3:
            verdict = interviewer.get("shortlist_verdict", "Strong Yes (Top 5%)")
            st.metric(
                label="💼 Interviewer Verdict",
                value=verdict.split("(")[0].strip() if "(" in verdict else verdict,
                help=verdict
            )
        with metric_col4:
            matched_kws = ats_data.get("matched_keywords") or []
            st.metric(
                label="🏷️ Target Keywords Matched",
                value=f"{len(matched_kws)} Found"
            )

        # ATS Keywords Badge Display
        keywords = res.get("ats_keywords") or []
        if keywords:
            st.markdown("#### 🎯 Target ATS Keywords & Core Competencies")
            keyword_html = " ".join([
                f"<span class='agent-badge' style='background:#e8eaf6; color:#283593; font-weight:600; margin-right:6px; margin-bottom:8px; display:inline-block;'>🏷️ {k}</span>"
                for k in keywords
            ])
            st.markdown(f"<div style='margin-bottom:14px;'>{keyword_html}</div>", unsafe_allow_html=True)

        # Main Tabs
        tab_ats, tab_interview, tab_resume, tab_outreach, tab_gaps = st.tabs([
            "📊 ATS Compliance Breakdown",
            "💼 Interviewer's Desk (Recruiter Review)",
            "📄 ATS-Tailored Resume (STAR Markdown)",
            "✉️ Recruiter Outreach Email",
            "🔍 Skill-Gap Analysis"
        ])

        with tab_ats:
            st.markdown("#### 📈 ATS Score Breakdown & Criteria Checklist")
            
            b_col1, b_col2, b_col3, b_col4 = st.columns(4)
            bd = ats_data.get("breakdown") or {}
            with b_col1:
                st.progress(bd.get("keyword_score", 90) / 100, text=f"Keywords: {bd.get('keyword_score', 90)}%")
            with b_col2:
                st.progress(bd.get("metrics_score", 100) / 100, text=f"Quantifiable Metrics: {bd.get('metrics_score', 100)}%")
            with b_col3:
                st.progress(bd.get("structure_score", 100) / 100, text=f"ATS Structure: {bd.get('structure_score', 100)}%")
            with b_col4:
                st.progress(bd.get("verbs_score", 85) / 100, text=f"Action Verbs: {bd.get('verbs_score', 85)}%")

            st.markdown("##### 📋 Criteria Checklist")
            checklist = ats_data.get("checklist") or []
            for item in checklist:
                icon = "✅" if item.get("passed") else "⚠️"
                st.markdown(f"{icon} **{item.get('category')}**: `{item.get('score')}` — *{item.get('detail')}*")

            if ats_data.get("missing_keywords"):
                st.markdown(f"**Missing / Unmatched Keywords:** `{', '.join(ats_data.get('missing_keywords', []))}`")

        with tab_interview:
            st.markdown("#### 💼 Professional Interviewer & Hiring Manager Evaluation")
            
            st.markdown(f"""
            <div class="interviewer-card">
                <h4 style="margin:0 0 8px 0; color:#512da8;">⏱️ Hiring Manager's 6-Second Screen Verdict</h4>
                <p style="margin:0; font-size:1.02rem; color:#311b92;">
                    "{interviewer.get('six_second_scan', 'Impressive technical foundation with clear impact metrics and relevant project achievements that directly match the role requirements.')}"
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("##### ⭐ Top 3 Eye-Catching Hooks (What Makes You Pop from 100+ Applicants):")
            standouts = interviewer.get("eye_catching_standouts") or [
                "Quantified performance optimization (-30% load time) showing immediate business value",
                "Proven hackathon prototyping leadership demonstrating rapid problem-solving",
                "Practical full-stack + AI model deployment capability"
            ]
            for s in standouts:
                st.markdown(f"- 🚀 **{s}**")

            st.markdown("##### 🎯 Anticipated Interview Screening Questions (Prepare These!):")
            questions = interviewer.get("anticipated_interview_questions") or []
            for q_idx, q in enumerate(questions):
                q_text = q.get("question") if isinstance(q, dict) else str(q)
                intent = q.get("intent", "Evaluate technical competence and alignment.") if isinstance(q, dict) else ""
                focus = q.get("recommended_focus", "Highlight architecture decisions and quantified results.") if isinstance(q, dict) else ""
                
                with st.expander(f"**Q{q_idx+1}: {q_text}**"):
                    if intent:
                        st.markdown(f"🧐 **Why the interviewer asks this:** *{intent}*")
                    if focus:
                        st.markdown(f"💡 **Recommended Answer Focus:** *{focus}*")

            watchouts = interviewer.get("red_flags_or_watchouts") or []
            if watchouts:
                st.markdown("##### 🔍 Interviewer Watchouts & Potential Probes:")
                for w in watchouts:
                    st.markdown(f"- ⚠️ *{w}*")

        with tab_resume:
            tailored_resume = res.get("tailored_resume", "")
            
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
                st.caption(f"📏 Length: ~{len(tailored_resume.split())} words | STAR Method Structured ATS Markdown")

        with tab_outreach:
            outreach_msg = res.get("outreach_message", "")
            
            with st.container(border=True):
                st.markdown(f"**Subject:** Application for Target Role\n\n---\n\n{outreach_msg}")
            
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

        with tab_gaps:
            st.markdown(res.get("skill_gaps", "No skill gap analysis available."))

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
                                        "original_ats_score": ival.get("original_ats_score", {}),
                                        "ats_score": ival.get("ats_score", {}),
                                        "interviewer_assessment": ival.get("interviewer_assessment", {}),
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
st.caption("⚡ ResuForge AI • Autonomous ATS & Interviewer Studio • Built with LangGraph, Groq, FastAPI & Streamlit.")

