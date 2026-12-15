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
from ats_checker import compute_ats_score
from interviewer import InterviewerAssessment, InterviewQuestion
from graph import graph
from api import app


class TestAIResumeAgent(unittest.TestCase):
    def test_resume_parser_with_sample(self):
        sample_path = "my_resume.pdf" if os.path.exists("my_resume.pdf") else os.path.join("evaluation", "samples", "sample_resume.pdf")
        self.assertTrue(os.path.exists(sample_path), f"No sample resume PDF found at {sample_path}")
        text = extract_resume_text(sample_path)
        self.assertTrue(len(text) > 50, "Extracted resume text is too short")
        print(f"✅ PDF Parser Test Passed ({sample_path}): extracted {len(text)} characters.")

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

    def test_ats_checker_scoring(self):
        sample_resume = "# Developer\n## Summary\nEngineered React apps with Python, reducing load times by 30%."
        job_text = "Looking for a Python and React Developer who can optimize performance."
        res = compute_ats_score(sample_resume, job_text, ["Python", "React", "Docker"])
        self.assertIn("overall_score", res)
        self.assertIn("breakdown", res)
        self.assertIn("checklist", res)
        self.assertGreaterEqual(res["overall_score"], 0)
        self.assertLessEqual(res["overall_score"], 100)
        print(f"✅ ATS Scoring Engine Test Passed: Score={res['overall_score']}, Grade={res['grade']}")

    def test_interviewer_schema(self):
        assessment = InterviewerAssessment(
            shortlist_verdict="Strong Yes (Top 5%)",
            six_second_scan="Standout candidate with quantifiable metric impact.",
            eye_catching_standouts=["-30% load time optimization", "Lead hackathon prototypes"],
            anticipated_interview_questions=[
                InterviewQuestion(
                    question="How did you achieve a 30% latency reduction?",
                    intent="Assess technical optimization skills",
                    recommended_focus="Explain profiling tools and asset compression"
                )
            ],
            red_flags_or_watchouts=["Verify cloud architecture experience"]
        )
        self.assertEqual(assessment.shortlist_verdict, "Strong Yes (Top 5%)")
        self.assertEqual(len(assessment.anticipated_interview_questions), 1)
        print("✅ Interviewer Assessment Schema Validation Test Passed.")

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

    def test_api_ats_check_endpoint(self):
        client = TestClient(app)
        response = client.post(
            "/api/ats-check",
            data={
                "job_description": "We need a Senior Python Developer with FastAPI and Docker.",
                "resume_text": "Experienced Python Developer with FastAPI and Docker experience."
            }
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("ats_score", data)
        print(f"✅ FastAPI /api/ats-check Endpoint Test Passed: Score={data['ats_score']['overall_score']}")

    def test_api_history_endpoint(self):
        client = TestClient(app)
        response = client.get("/api/history")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("history", data)
        print(f"✅ FastAPI History Test Passed: {len(data['history'])} runs recorded.")


if __name__ == "__main__":
    unittest.main()
