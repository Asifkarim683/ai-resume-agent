import os
import sys
import unittest
from fastapi.testclient import TestClient

# Ensure UTF-8 stdout on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


from agent_state import AgentState
from resume_parser import extract_resume_text
from generator import TailoredOutput
from graph import graph, create_state_graph
from api import app

class TestAIResumeAgent(unittest.TestCase):
    def test_resume_parser_with_sample(self):
        if os.path.exists("my_resume.pdf"):
            text = extract_resume_text("my_resume.pdf")
            self.assertTrue(len(text) > 50, "Extracted resume text is too short")
            print(f"✅ PDF Parser Test Passed: extracted {len(text)} characters.")
        else:
            print("⚠️ my_resume.pdf not found; skipping file test.")

    def test_pydantic_schema(self):
        sample = TailoredOutput(
            ats_keywords=["Python", "FastAPI", "React", "Docker", "Machine Learning"],
            tailored_resume="# ASIF KARIM\n\n## PROFESSIONAL SUMMARY\nExperienced Software Engineer...",
            outreach_message="Dear Hiring Manager, I am thrilled to apply..."
        )
        self.assertEqual(len(sample.ats_keywords), 5)
        self.assertTrue(sample.tailored_resume.startswith("# ASIF KARIM"))
        self.assertEqual(sample.outreach_message, "Dear Hiring Manager, I am thrilled to apply...")
        print("✅ Pydantic Schema Validation Test Passed (with ATS keywords and Markdown resume).")

    def test_graph_nodes(self):
        nodes = list(graph.nodes.keys())
        expected = ["__start__", "parse_resume", "scrape_job", "analyze_gaps", "generate_outputs", "human_approval", "handle_error"]
        for exp in expected:
            self.assertIn(exp, nodes)
        print("✅ LangGraph Node Architecture Test Passed:", nodes)

    def test_api_health_endpoint(self):
        client = TestClient(app)
        response = client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        print("✅ FastAPI Health Check Test Passed:", data)

    def test_api_history_endpoint(self):
        client = TestClient(app)
        response = client.get("/api/history")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("history", data)
        print(f"✅ FastAPI History Test Passed: {len(data['history'])} runs recorded.")


if __name__ == "__main__":
    unittest.main()
