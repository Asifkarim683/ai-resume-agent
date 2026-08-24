# PRD: Resume Match & Outreach Agent — Web App & Deployment

## 1. Purpose

Convert the existing CLI-based LangGraph agent into a deployable web application, suitable for a live portfolio demo and interview walkthroughs. This PRD intentionally scopes out infrastructure (RAG, Kubernetes/autoscaling) that does not match this project's actual usage pattern — see Section 6 for rationale.

## 2. Goals

- Let a user upload a resume PDF and paste a job URL through a browser, and see the agent's pipeline run live.
- Preserve the human-in-the-loop approval gate as a real UI interaction (approve/reject buttons), not just a CLI prompt.
- Ship something genuinely deployable and demoable with a public URL, within a realistic scope for one person.
- Fix a known fragility (marker-based text splitting in `generator.py`) using structured output, since we're touching that code anyway.

## 3. Non-Goals (explicitly out of scope, and why)

| Excluded | Why |
|---|---|
| RAG / vector database | No large, unstructured knowledge base exists in this system — each run works with exactly one resume and one job posting, both small enough to fit in a single prompt. Adding RAG would solve a problem this project doesn't have. |
| Kubernetes / autoscaling | This is a low-traffic portfolio demo, not a product with unpredictable production load. A single deployed container is sufficient and honestly more impressive when it's clean and functional. |
| User accounts / auth / multi-tenancy | Adds real complexity (sessions, DB, security surface) with no benefit to the demo's purpose. |
| Multi-LLM-provider routing UI | Interesting but orthogonal to the core agent story; not worth the scope. |

## 4. Architecture

```
┌─────────────────┐      HTTP       ┌──────────────────┐
│   Frontend (UI)  │ ───────────────▶│   FastAPI backend │
│  Streamlit or    │                  │  wraps existing   │
│  simple React    │◀─────────────────│  LangGraph graph.py│
└─────────────────┘   JSON responses └──────────────────┘
                                              │
                                              ▼
                                     ┌──────────────────┐
                                     │ Existing pipeline │
                                     │ parse → scrape →  │
                                     │ reason → generate │
                                     │ → human approval  │
                                     └──────────────────┘
```

**Key decision: reuse the existing graph, don't rewrite it.** The FastAPI layer is a thin wrapper — it calls `graph.invoke()` / `graph.invoke(Command(resume=...))` exactly as the CLI version did. This keeps your LangGraph logic identical (and identically explainable) whether it's driven by a terminal or a browser.

### Recommended stack

- **Backend:** FastAPI (async, clean, minimal boilerplate, pairs naturally with LangGraph's Python-native API)
- **Frontend:** Streamlit for the fastest realistic path to a working, good-looking UI without learning a new frontend framework mid-project. (Alternative: a small React app, only if you specifically want React on your resume — adds real time cost.)
- **Checkpointer:** Swap `MemorySaver` for `SqliteSaver` — still simple, but persists interrupted graph state to disk instead of memory, so a paused approval survives a server restart. This is a meaningful, cheap upgrade.
- **Containerization:** Single `Dockerfile`, single container. No orchestration needed.
- **Deployment target:** Render, Railway, or Fly.io — all have generous free/cheap tiers and near-zero deployment ceremony compared to AWS/GCP setups.

## 5. User Flow (Web)

1. User lands on a simple page: upload resume PDF, paste job URL, click "Analyze."
2. Backend runs the graph up through `generate_outputs_node`, same as before.
3. UI displays the generated tailored resume and outreach message, with **Approve** / **Reject** buttons — this is the interrupt point made visual instead of a terminal `input()`.
4. Clicking Approve sends the resume signal to the backend, which calls `graph.invoke(Command(resume=True), config=...)`, finishing the graph.
5. Final approved output is shown, with a download button for the resume text.
6. Clicking Reject ends the run cleanly (or, as a stretch goal — see Section 7 — offers a "regenerate" option).

## 6. Structured Output Fix (while we're in this code)

Replace the fragile `===RESUME===` / `===OUTREACH===` marker-splitting in `generator.py` with the LLM provider's structured/JSON output mode (Groq supports OpenAI-compatible `response_format={"type": "json_object"}`). This removes the `IndexError` failure class entirely, rather than just catching it — a stronger fix than the try/except we added earlier, and worth explicitly mentioning as an iteration in your project's story ("first I handled the error, then I redesigned to prevent it").

## 7. Stretch Goals (only after the above works end-to-end)

Ordered by effort-to-impact ratio:

1. **Streaming step-by-step progress in the UI** ("Parsing resume... Scraping job posting... Analyzing gaps...") — LangGraph supports streaming node execution natively; this is a genuinely strong visual demo of the observe-think-act loop, and relatively cheap to add given the graph already exists.
2. **Regenerate-on-reject** — if rejected, prompt the user for feedback ("what should change?") and re-run `generate_outputs_node` with that feedback appended to the prompt. Small addition, nicely demonstrates iterative agent behavior.
3. **Basic request logging** (e.g., to a simple SQLite table) — timestamp, job URL, approved/rejected — gives you a real "here's usage of my deployed agent" screenshot for interviews.

## 8. Milestones

| Milestone | Deliverable |
|---|---|
| M1 | FastAPI backend wrapping existing graph, tested via `curl`/Postman, no UI yet |
| M2 | Streamlit frontend calling the backend, full flow working locally |
| M3 | Structured-output fix in `generator.py` |
| M4 | Dockerfile + successful local container run |
| M5 | Deployed to Render/Railway/Fly.io with a public URL |
| M6 (stretch) | One of the Section 7 items |

## 9. What to say about this in an interview

- Why RAG and autoscaling were deliberately excluded (Section 3) — this is a stronger signal than including them for buzzword coverage. Being able to justify a scope decision is a senior-engineer trait.
- The approval gate as a real UI interaction is your strongest, most differentiated talking point — most beginner agent projects don't implement human-in-the-loop at all.
- The error-handling → structured-output progression (Section 6) shows iterative engineering judgment, not just "it works."
