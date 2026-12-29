"""Automated FastAPI Service Integration Tests for TalentFlow Agentic Platform."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from sprints_orchestrator.api import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "talentflow-agentic-api"
    assert body["indexed_chunks"] >= 6
    assert "advisor" in body["agents"]
    assert "hitl_review" in body["agents"]


def test_ui_and_swagger_docs(client: TestClient) -> None:
    ui = client.get("/")
    assert ui.status_code == 200
    assert "TalentFlow AI" in ui.text

    docs = client.get("/docs")
    assert docs.status_code == 200

    schema = client.get("/openapi.json").json()
    for path in ("/health", "/learners", "/chat", "/hitl/resume"):
        assert path in schema["paths"]


def test_learners_endpoint_readonly(client: TestClient) -> None:
    resp = client.get("/learners")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] >= 1
    assert any(row["learner_id"] == "SPR-1001" for row in body["learners"])


def test_chat_advisor_agentic_rag(client: TestClient) -> None:
    resp = client.post(
        "/chat",
        json={
            "learner_id": "SPR-1001",
            "session_id": "api_rag_1",
            "message": "How does Sprint 2 isolate learner memory and enforce the Evaluator-Optimizer cap?",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["route"] == "advisor"
    assert body["interrupted"] is False
    assert body["rag_latency_ms"] is not None and body["rag_latency_ms"] < 1000.0
    assert len(body["citations"]) >= 1
    assert len(body["handoff_log"]) >= 1


def test_chat_assessor_safe_and_malicious_code(client: TestClient) -> None:
    safe = client.post(
        "/chat",
        json={
            "learner_id": "SPR-1002",
            "session_id": "api_code_ok",
            "message": "Please grade my Python assignment.",
            "submitted_code": "def double(x):\n    return x * 2\n",
            "test_code": "assert double(5) == 10\n",
            "simulate_strict_judge": True,
        },
    )
    assert safe.status_code == 200
    safe_body = safe.json()
    assert safe_body["route"] == "assessor"
    assert safe_body["grading_feedback"]["score"] == 100
    assert 2 <= safe_body["refinement_iterations"] <= 3

    malicious = client.post(
        "/chat",
        json={
            "learner_id": "SPR-1007",
            "session_id": "api_code_bad",
            "message": "Grade my Python script.",
            "submitted_code": "import os\nos.system('whoami')\n",
        },
    )
    assert malicious.status_code == 200
    mal_body = malicious.json()
    assert mal_body["route"] == "assessor"
    assert mal_body["sandbox_result"]["security_blocked"] is True


def test_chat_career_matcher_hitl_interrupt_and_resume(client: TestClient) -> None:
    first = client.post(
        "/chat",
        json={
            "learner_id": "SPR-1013",
            "session_id": "api_hitl_1013",
            "message": "Check my placement readiness and employer matches for Fawry and e& Egypt.",
        },
    )
    assert first.status_code == 200
    first_body = first.json()
    assert first_body["route"] == "career_matcher"
    assert first_body["interrupted"] is True
    assert "hitl_review" in first_body["next_nodes"]
    assert first_body["interrupt_payload"]["learner_id"] == "SPR-1013"

    resumed = client.post(
        "/hitl/resume",
        json={
            "learner_id": "SPR-1013",
            "session_id": "api_hitl_1013",
            "decision": "approved",
            "advisor_name": "Mohamed Atef El-Sayed",
            "advisor_notes": "Approved via FastAPI HITL endpoint.",
        },
    )
    assert resumed.status_code == 200
    res_body = resumed.json()
    assert res_body["interrupted"] is False
    assert "[HITL APPROVED" in res_body["final_response"]
    assert res_body["hitl_decision"]["decision"] == "approved"


def test_chat_unknown_learner_fallback(client: TestClient) -> None:
    resp = client.post(
        "/chat",
        json={
            "learner_id": "SPR-9999",
            "session_id": "api_unknown",
            "message": "What is my target salary and employer match?",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["interrupted"] is False
    assert body["unable_to_verify"]["status"] == "Unable to verify"


def test_hitl_resume_without_interrupt_returns_409(client: TestClient) -> None:
    resp = client.post(
        "/hitl/resume",
        json={
            "learner_id": "SPR-1001",
            "session_id": "nonexistent_interrupt",
            "decision": "approved",
        },
    )
    assert resp.status_code == 409


def test_chat_rejects_empty_and_out_of_domain_queries(client: TestClient) -> None:
    empty = client.post(
        "/chat",
        json={"learner_id": "SPR-1001", "session_id": "api_empty", "message": ""},
    )
    assert empty.status_code == 422

    ood = client.post(
        "/chat",
        json={
            "learner_id": "SPR-1001",
            "session_id": "api_ood",
            "message": "Give me a recipe for Egyptian koshary and today's Bitcoin price.",
        },
    )
    assert ood.status_code == 200
    body = ood.json()
    assert body["unable_to_verify"]["status"] == "Unable to verify"
    assert "Unable to verify" in body["final_response"]
