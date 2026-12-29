"""Comprehensive Production Security, Persistence, RBAC, RAG & UX Regression Tests."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from sprints_orchestrator.agents.advisor import _clean_snippet
from sprints_orchestrator.api import app
from sprints_orchestrator.auth import create_access_token, decode_access_token
from sprints_orchestrator.config import OrchestratorConfig
from sprints_orchestrator.db_setup import initialize_sqlite_db
from sprints_orchestrator.graph import SprintsOrchestratorApp, classify_intent, classify_intent_deterministic
from sprints_orchestrator.rag.vectorstore import SprintsFastEmbeddingFunction
from sprints_orchestrator.rate_limit import GLOBAL_RATE_LIMITER
from sprints_orchestrator.tools.python_repl import _build_safe_subprocess_env, run_sandboxed_python


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def _login(client: TestClient, username: str, password: str) -> dict[str, str]:
    resp = client.post("/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# 1. Hardened 4-Layer Python Sandbox Security Tests (incl. test_code vulnerability!)
# ---------------------------------------------------------------------------
def test_sandbox_blocks_malicious_test_code_bypass() -> None:
    """CRITICAL FIX: Malicious payloads injected via test_code must be AST-blocked."""
    safe_code = "def add(a, b):\n    return a + b\n"
    exploits = [
        "().__class__.__bases__[0].__subclasses__()",
        "import os; os.system('whoami')",
        "eval('1+1')",
        "open('pwn.txt', 'w').write('x')",
    ]
    for payload in exploits:
        res = run_sandboxed_python(code=safe_code, test_code=payload)
        assert res.security_blocked is True, f"Failed to block test_code exploit: {payload}"
        assert res.success is False
        assert "test_code" in (res.violation_reason or res.stderr)


def test_sandbox_blocks_memory_and_exponentiation_dos() -> None:
    """Static AST DoS guards block huge allocations and exponentiation attacks."""
    for dos_code in [
        "x = 'a' * (10**9)",
        "y = 2 ** 1000000",
        "z = 1 << 50000",
    ]:
        res = run_sandboxed_python(dos_code)
        assert res.security_blocked is True, f"Failed to block DoS payload: {dos_code}"
        assert res.success is False


def test_sandbox_scrubs_host_secrets_from_subprocess_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Subprocess environment must never expose GROQ_API_KEY or JWT secrets."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_super_secret_test_key")
    monkeypatch.setenv("TALENTFLOW_JWT_SECRET", "super_secret_jwt")
    safe_env = _build_safe_subprocess_env()
    assert "GROQ_API_KEY" not in safe_env
    assert "TALENTFLOW_JWT_SECRET" not in safe_env


# ---------------------------------------------------------------------------
# 2. JWT Authentication, RBAC & Rate Limiting Tests
# ---------------------------------------------------------------------------
def test_jwt_lifecycle_and_rbac_enforcement(client: TestClient) -> None:
    """Verify HS256 JWT login, learner scoping, advisor HITL permissions, and admin-only routes."""
    # Invalid login rejected
    bad = client.post("/auth/login", json={"username": "advisor", "password": "wrong"})
    assert bad.status_code == 401

    learner_h = _login(client, "learner", "learner123")
    advisor_h = _login(client, "advisor", "advisor123")
    admin_h = _login(client, "admin", "admin123")

    # Tampered token rejected with 401
    tampered = client.get("/auth/me", headers={"Authorization": "Bearer invalid.jwt.token"})
    assert tampered.status_code == 401

    # Learner cannot access HITL queue or admin endpoints (403 Forbidden)
    assert client.get("/hitl/queue", headers=learner_h).status_code == 403
    assert client.post(
        "/hitl/resume",
        headers=learner_h,
        json={"learner_id": "SPR-1001", "session_id": "s1", "decision": "approved"},
    ).status_code == 403
    assert client.post(
        "/admin/curriculum",
        headers=learner_h,
        json={"filename": "hack.md", "content": "Unauthorized curriculum injection attempt here."},
    ).status_code == 403

    # Learner SPR-1001 cannot impersonate SPR-1013 on /chat
    impersonate = client.post(
        "/chat",
        headers=learner_h,
        json={"learner_id": "SPR-1013", "session_id": "imp", "message": "What is my salary?"},
    )
    assert impersonate.status_code == 403

    # Advisor CAN view HITL queue, but CANNOT access Admin CRUD
    assert client.get("/hitl/queue", headers=advisor_h).status_code == 200
    assert client.delete("/admin/learners/SPR-9999", headers=advisor_h).status_code == 403

    # Admin CAN access /auth/me with role='admin'
    me = client.get("/auth/me", headers=admin_h)
    assert me.status_code == 200
    assert me.json()["role"] == "admin"


def test_strict_auth_required_mode_rejects_anonymous(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When TALENTFLOW_AUTH_REQUIRED=true, unauthenticated calls get 401 Unauthorized."""
    monkeypatch.setenv("TALENTFLOW_AUTH_REQUIRED", "true")
    resp = client.post(
        "/chat",
        json={"learner_id": "SPR-1001", "session_id": "anon_block", "message": "Hello"},
    )
    assert resp.status_code == 401


def test_rate_limiter_enforces_429_with_headers(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rate limiter returns 429 Too Many Requests with standard Retry-After headers."""
    GLOBAL_RATE_LIMITER.reset()
    monkeypatch.setenv("TALENTFLOW_RATE_LIMIT_PER_MIN", "2")
    advisor_h = _login(client, "advisor", "advisor123")
    payload = {
        "learner_id": "SPR-1001",
        "session_id": "rl_test",
        "message": "What is the ChromaDB latency SLA in Sprint 1?",
        "use_llm": False,
    }
    r1 = client.post("/chat", headers=advisor_h, json=payload)
    r2 = client.post("/chat", headers=advisor_h, json=payload)
    r3 = client.post("/chat", headers=advisor_h, json=payload)
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert "Retry-After" in r3.headers
    GLOBAL_RATE_LIMITER.reset()


# ---------------------------------------------------------------------------
# 3. Persistent Checkpointing (Survives App Restart!) + HITL Queue + Reports
# ---------------------------------------------------------------------------
def test_sqlite_checkpointer_persists_hitl_across_app_restart(tmp_path: Path) -> None:
    """A paused HITL interrupt created in App 1 must resume cleanly in a fresh App 2 instance."""
    cfg = OrchestratorConfig(
        checkpoint_db_path=tmp_path / "checkpoints.sqlite",
        platform_state_db_path=tmp_path / "platform_state.sqlite",
        chroma_persist_dir=tmp_path / "chroma",
    )
    initialize_sqlite_db(cfg.learner_csv_path, cfg.learner_db_path)

    app1 = SprintsOrchestratorApp(config=cfg, checkpointer_backend="sqlite")
    assert app1.checkpointer_backend == "sqlite"

    paused = app1.run_turn(
        learner_id="SPR-1013",
        user_query="Check my placement readiness and employer matches for Fawry.",
        session_suffix="restart_survive_1",
        use_llm=False,
    )
    assert paused["interrupted"] is True
    assert len(app1.session_store.list_hitl_queue("pending")) == 1

    # Simulate full server restart with a brand new orchestrator instance pointing to the same SQLite files
    app2 = SprintsOrchestratorApp(config=cfg, checkpointer_backend="sqlite")
    resumed = app2.resume_hitl(
        learner_id="SPR-1013",
        decision="modified",
        advisor_name="Mohamed Atef El-Sayed",
        advisor_notes="Prioritizing Vodafone Egypt track.",
        override_employer="Vodafone Egypt",
        session_suffix="restart_survive_1",
    )
    assert resumed["interrupted"] is False
    assert "[HITL MODIFIED" in resumed["state"]["final_response"]
    assert "Vodafone Egypt" in resumed["state"]["final_response"]
    assert len(app2.session_store.list_hitl_queue("pending")) == 0
    assert len(app2.session_store.list_hitl_queue("modified")) == 1


def test_hitl_queue_sessions_partners_metrics_and_report_export(client: TestClient) -> None:
    """Verify HITL queue, partners table, multi-turn history, metrics, and MD/HTML report export."""
    GLOBAL_RATE_LIMITER.reset()
    advisor_h = _login(client, "advisor", "advisor123")

    # Trigger HITL pause
    sid = "prod_queue_1"
    r = client.post(
        "/chat",
        headers=advisor_h,
        json={
            "learner_id": "SPR-1013",
            "session_id": sid,
            "message": "Check my placement readiness for Fawry and Swvl.",
            "use_llm": False,
        },
    )
    assert r.status_code == 200
    assert r.json()["interrupted"] is True
    assert "token_usage" in r.json()

    # Check queue shows pending item
    q = client.get("/hitl/queue?status_filter=pending", headers=advisor_h)
    assert q.status_code == 200
    assert any(it["thread_id"] == f"SPR-1013::{sid}" for it in q.json()["items"])

    # Resolve as rejected via HITL endpoint
    res = client.post(
        "/hitl/resume",
        headers=advisor_h,
        json={
            "learner_id": "SPR-1013",
            "session_id": sid,
            "decision": "rejected",
            "advisor_notes": "Hold for mock interview.",
        },
    )
    assert res.status_code == 200
    assert res.json()["hitl_decision"]["decision"] == "rejected"

    # Partners, sessions, history, metrics, and report export all succeed
    assert client.get("/partners", headers=advisor_h).json()["count"] >= 10
    hist = client.get(f"/sessions/SPR-1013::{sid}/history", headers=advisor_h)
    assert hist.status_code == 200
    assert hist.json()["count"] >= 2

    md_rep = client.get(f"/reports/SPR-1013::{sid}?format=markdown", headers=advisor_h)
    assert md_rep.status_code == 200
    assert "TalentFlow AI" in md_rep.text
    assert "REJECTED" in md_rep.text

    html_rep = client.get(f"/reports/SPR-1013::{sid}?format=html", headers=advisor_h)
    assert html_rep.status_code == 200
    assert "window.print()" in html_rep.text

    metrics = client.get("/metrics", headers=advisor_h)
    assert metrics.status_code == 200
    assert metrics.json()["total_turns"] >= 2


def test_admin_learner_crud_and_curriculum_upload(client: TestClient) -> None:
    """Admin can create/delete learners and dynamically index new curriculum documents."""
    admin_h = _login(client, "admin", "admin123")

    create_resp = client.post(
        "/admin/learners",
        headers=admin_h,
        json={
            "learner_id": "SPR-2099",
            "name": "Test Graduate",
            "bootcamp_track": "Advanced Agentic AI",
            "completed_modules": 12,
            "python_assignment_score": 96,
            "target_salary_egp": 35000,
            "preferred_employers": "Fawry",
            "readiness_status": "Ready for Placement",
        },
    )
    assert create_resp.status_code == 201
    learners = client.get("/learners", headers=admin_h).json()["learners"]
    assert any(l["learner_id"] == "SPR-2099" for l in learners)

    del_resp = client.delete("/admin/learners/SPR-2099", headers=admin_h)
    assert del_resp.status_code == 200

    # Upload temporary curriculum doc, verify indexing, then clean up file
    up_resp = client.post(
        "/admin/curriculum",
        headers=admin_h,
        json={
            "filename": "_pytest_temp_governance.md",
            "content": "## Module 10: Enterprise Governance\nTalentFlow uses HS256 JWT RBAC and SqliteSaver.",
        },
    )
    assert up_resp.status_code == 201
    assert up_resp.json()["chunks_added"] >= 1
    temp_doc = Path(__file__).resolve().parents[1] / "data" / "curriculum" / "_pytest_temp_governance.md"
    if temp_doc.exists():
        temp_doc.unlink()


# ---------------------------------------------------------------------------
# 4. Multilingual Embeddings, Arabic Routing, Local Mode Quality & LLM Mock Tests
# ---------------------------------------------------------------------------
def test_multilingual_fast_embedder_handles_pure_arabic_text() -> None:
    """Upgraded fast embedder must generate non-zero L2-normalized vectors for Arabic."""
    embedder = SprintsFastEmbeddingFunction(dim=384)
    v1, v2 = embedder(["تقييم كود بايثون والأمان في الساندبوكس", "تقييم كود بايثون"])
    assert sum(abs(x) for x in v1) > 0.0
    cosine = sum(a * b for a, b in zip(v1, v2))
    assert cosine > 0.4


def test_arabic_career_routing_and_llm_structured_router() -> None:
    """Arabic career queries route to career_matcher; LLM router parses structured JSON."""
    ar_dec = classify_intent_deterministic("عايز أعرف مرتبي كام والشركات المناسبة لتوظيفي؟")
    assert ar_dec.target_agent == "career_matcher"
    assert ar_dec.requires_hitl is True

    # Mock Groq LLM router returning structured JSON
    mock_usage = {
        "model": "openai/gpt-oss-120b",
        "prompt_tokens": 50,
        "completion_tokens": 20,
        "total_tokens": 70,
        "estimated_cost_usd": 0.00002,
        "llm_calls": 1,
        "llm_latency_ms": 120.0,
    }
    with (
        patch("sprints_orchestrator.graph.is_groq_enabled", return_value=True),
        patch(
            "sprints_orchestrator.graph.call_groq_json",
            return_value=(
                {
                    "target_agent": "career_matcher",
                    "confidence": 0.97,
                    "rationale": "LLM detected career inquiry.",
                    "requires_hitl": True,
                },
                mock_usage,
            ),
        ),
    ):
        dec, usage = classify_intent("Am I ready for a role?", use_llm=True)
        assert dec.target_agent == "career_matcher"
        assert usage["total_tokens"] == 70


def test_local_mode_fixes_no_midword_truncation_and_clean_judge_refinement(client: TestClient) -> None:
    """Verify local RAG snippet never cuts mid-word and local Judge v2 doesn't dump raw prompt critique."""
    sample = "# Header\n" + ("word " * 120)
    snippet = _clean_snippet(sample, max_chars=100)
    assert not snippet.endswith("wor...")
    assert snippet.endswith("...")

    resp = client.post(
        "/chat",
        json={
            "learner_id": "SPR-1001",
            "session_id": "local_judge_clean",
            "message": "Grade my code",
            "submitted_code": "def f(x: int) -> int:\n    '''Double x.'''\n    return x * 2\n",
            "test_code": "assert f(3) == 6\n",
            "simulate_strict_judge": True,
            "use_llm": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "[Refined v2:" not in body["final_response"]
    assert "Rubric Breakdown" in body["final_response"]


def test_hf_space_gradio_app_syntax_and_fixes_present() -> None:
    """Verify synced hf_space/app.py has valid Python syntax and includes all 4 UI bug fixes."""
    root = Path(__file__).resolve().parents[1]
    hf_app_path = root / "hf_space" / "app.py"
    assert hf_app_path.exists()
    assert (root / "hf_space" / "requirements.txt").exists()
    assert (root / "docker-compose.yml").exists()
    source = hf_app_path.read_text(encoding="utf-8")
    ast.parse(source)
    assert "@media (max-width: 900px)" in source
    assert "Unverified (" in source
    assert 'hitl_decision_val == "rejected"' in source
    assert "ADVISOR AUTH REQUIRED" in source


def test_postgres_driver_and_onnx_embedder_wired_cleanly() -> None:
    """Verify PostgresSaver driver is installed and ONNX semantic embedder class is importable."""
    import psycopg
    from langgraph.checkpoint.postgres import PostgresSaver
    from sprints_orchestrator.rag.vectorstore import ChromaONNXEmbeddingFunction

    assert psycopg is not None
    assert PostgresSaver is not None
    assert ChromaONNXEmbeddingFunction.name() == "sprints_onnx_minilm"
