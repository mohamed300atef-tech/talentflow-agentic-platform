"""Live Portfolio & Production Console for TalentFlow AI (Hugging Face Spaces Gradio App v3).

Author: Mohamed Atef El-Sayed — AI Systems Engineer
Upgrades & QA Fixes Applied:
1. Fixed KPI contradiction bug (`SCORE / PASSES` never displays `Verified` on `Unable to verify` / OOD).
2. Fixed mobile responsive layout (`@media (max-width: 900px)` clean single-column stacking, zero overflow).
3. Fixed desktop container width (`1360px`), removed destructive KPI text clipping, added HF badge top clearance.
4. Fixed `HITL REJECTED` / `HITL MODIFIED` tone colors (red for Rejected, amber for Modified, green for Approved).
5. Added Multi-Turn Session History, Live HITL Pending Queue, Learners & Partners Explorer, Role Auth Gate,
   Token & USD Cost Telemetry, and Downloadable Markdown Report Export.
"""

from __future__ import annotations

import html
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# Support running both directly inside this repository OR standalone on Hugging Face Spaces
_THIS_DIR = Path(__file__).resolve().parent
_LOCAL_SRC = _THIS_DIR.parent / "src"
REPO_URL = "https://github.com/mohamed300atef-tech/talentflow-agentic-platform.git"
REPO_DIR = _THIS_DIR / "_talentflow_repo"


def _ensure_repo() -> None:
    if (_LOCAL_SRC / "sprints_orchestrator").exists():
        src_path = str(_LOCAL_SRC)
    else:
        if not (REPO_DIR / "src" / "sprints_orchestrator").exists():
            subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)
        else:
            subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=False)
        src_path = str(REPO_DIR / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)


_ensure_repo()

import gradio as gr  # noqa: E402

try:
    import spaces  # type: ignore[import-not-found]
except Exception:  # Allow running locally outside HF ZeroGPU
    class _DummySpaces:
        @staticmethod
        def GPU(**_kwargs):
            return lambda fn: fn
    spaces = _DummySpaces()  # type: ignore[assignment]

from sprints_orchestrator.auth import AuthStore  # noqa: E402
from sprints_orchestrator.db_setup import initialize_sqlite_db  # noqa: E402
from sprints_orchestrator.graph import SprintsOrchestratorApp  # noqa: E402
from sprints_orchestrator.llm import is_groq_enabled  # noqa: E402
from sprints_orchestrator.reports import generate_markdown_report  # noqa: E402
from sprints_orchestrator.tools.sql_tool import execute_readonly_sql  # noqa: E402


@spaces.GPU(duration=10)
def _zerogpu_probe() -> str:
    """Satisfy Hugging Face ZeroGPU startup check while keeping persistent SQLite checkpointer."""
    return "ok"


initialize_sqlite_db()
ORCH = SprintsOrchestratorApp()
AUTH_STORE = AuthStore(db_path=ORCH.config.platform_state_db_path)
CHUNK_COUNT = ORCH.vectorstore.ingest_curriculum(reset=True)
BACKEND_NAME = ORCH.vectorstore.backend_name
EMBED_BACKEND = ORCH.vectorstore.embedding_backend
CHECKPOINTER_NAME = ORCH.checkpointer_backend
GROQ_ON = is_groq_enabled()
LLM_MODE = "Groq Live LLM" if GROQ_ON else "Deterministic Fallback"


def _load_learner_choices() -> list[str]:
    res = execute_readonly_sql(
        "SELECT learner_id FROM learners ORDER BY learner_id LIMIT 50",
        db_path=ORCH.config.learner_db_path,
    )
    ids = [row["learner_id"] for row in res.get("rows", [])] if res.get("ok") else ["SPR-1001", "SPR-1013"]
    if "SPR-9999" not in ids:
        ids.append("SPR-9999")
    return ids


LEARNER_CHOICES = _load_learner_choices()
EMPLOYER_CHOICES = [
    "None (Keep Matched)",
    "Fawry",
    "Swvl",
    "e& Egypt",
    "Vodafone Egypt",
    "Paymob",
]

CUSTOM_CSS = """
.gradio-container {
    max-width: 1360px !important;
    margin: 0 auto !important;
    padding: 52px 20px 44px !important;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    overflow-x: hidden !important;
}
.tf-preset-row {
    gap: 8px !important;
    margin-bottom: 8px !important;
}
.tf-preset-row button {
    border-radius: 10px !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    background: rgba(15, 23, 42, 0.78) !important;
    color: #e2e8f0 !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    padding: 9px 12px !important;
    transition: all 0.16s ease !important;
    min-height: 40px !important;
}
.tf-preset-row button:hover {
    border-color: #38bdf8 !important;
    background: rgba(30, 41, 59, 0.96) !important;
    transform: translateY(-1px) !important;
}
.tf-primary-btn button {
    background: linear-gradient(135deg, #0284c7, #2563eb) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 0.94rem !important;
    border-radius: 10px !important;
    padding: 11px 18px !important;
    min-height: 44px !important;
    box-shadow: 0 6px 20px rgba(37, 99, 235, 0.28) !important;
}
.tf-panel {
    background: rgba(15, 23, 42, 0.58) !important;
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
    border-radius: 14px !important;
    padding: 16px !important;
    min-width: 0 !important;
}
.tf-hitl-card {
    background: rgba(245, 158, 11, 0.08) !important;
    border: 1px solid rgba(245, 158, 11, 0.45) !important;
    border-radius: 12px !important;
    padding: 14px !important;
    margin-top: 10px !important;
}
.tf-response-box {
    background: rgba(2, 6, 23, 0.65) !important;
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
    border-radius: 12px !important;
    padding: 16px 18px !important;
    min-height: 150px !important;
    line-height: 1.65 !important;
    word-break: break-word !important;
}
.tf-compact-code .cm-editor {
    max-height: 210px !important;
    font-size: 0.84rem !important;
}
.tf-compact-tests .cm-editor {
    max-height: 115px !important;
    font-size: 0.84rem !important;
}
/* Mobile responsive stacking (fixes 390x844 horizontal overflow bug) */
@media (max-width: 900px) {
    .gradio-container {
        padding: 48px 10px 32px !important;
    }
    .tf-main-split, .tf-preset-row {
        flex-direction: column !important;
    }
    .tf-main-split > div, .tf-panel {
        width: 100% !important;
        min-width: 100% !important;
        max-width: 100% !important;
    }
}
footer { display: none !important; }
"""


def _render_hero() -> str:
    llm_color = "#22c55e" if GROQ_ON else "#38bdf8"
    return f"""
    <div style="
        background: linear-gradient(135deg, #0f172a 0%, #111c33 55%, #0c192c 100%);
        border: 1px solid rgba(56, 189, 248, 0.24);
        border-radius: 16px;
        padding: 18px 22px;
        margin-bottom: 14px;
        box-shadow: 0 10px 30px rgba(2, 6, 23, 0.45);
    ">
      <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:14px;">
        <div>
          <div style="font-size:1.38rem; font-weight:800; color:#f8fafc; letter-spacing:-0.02em;">
            TalentFlow AI — Production Multi-Agent Orchestrator v3
          </div>
          <div style="font-size:0.86rem; color:#94a3b8; margin-top:4px;">
            LangGraph ({html.escape(CHECKPOINTER_NAME)}) · {html.escape(EMBED_BACKEND)} RAG · 4-Layer Hardened Sandbox · RBAC HITL Queue · Cost Telemetry
          </div>
          <div style="font-size:0.78rem; color:#cbd5e1; margin-top:5px;">
            Engineered by <strong style="color:#f8fafc;">Mohamed Atef El-Sayed</strong> · AI Systems Engineer
          </div>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center;">
          <span style="background:rgba(34,197,94,0.12); border:1px solid rgba(34,197,94,0.38); color:#86efac; padding:5px 11px; border-radius:999px; font-size:0.75rem; font-weight:600;">
            {html.escape(BACKEND_NAME)} · {CHUNK_COUNT} chunks
          </span>
          <span style="background:rgba(56,189,248,0.12); border:1px solid {llm_color}66; color:#e0f2fe; padding:5px 11px; border-radius:999px; font-size:0.75rem; font-weight:600;">
            {html.escape(LLM_MODE)}
          </span>
          <a href="https://github.com/mohamed300atef-tech/talentflow-agentic-platform" target="_blank" rel="noopener"
             style="background:rgba(255,255,255,0.06); border:1px solid rgba(148,163,184,0.35); color:#f8fafc; padding:5px 12px; border-radius:999px; font-size:0.75rem; font-weight:600; text-decoration:none;">
            GitHub &amp; FastAPI Repo ↗
          </a>
        </div>
      </div>
    </div>
    """


def _render_pipeline(
    route: str = "idle",
    interrupted: bool = False,
    hitl_decision: str | None = None,
    blocked: bool = False,
    unable: bool = False,
) -> str:
    nodes = [
        ("supervisor", "1. Supervisor", "LLM / Typed Router"),
        ("advisor", "2a. Advisor", "Semantic RAG"),
        ("assessor", "2b. Assessor", "4-Layer Sandbox"),
        ("career_matcher", "2c. Career SQL", "Read-Only SQLite"),
        ("hitl", "3. HITL Gate", "interrupt / resume"),
    ]

    def _style(key: str) -> tuple[str, str, str]:
        if route == "idle":
            return "rgba(15,23,42,0.55)", "rgba(148,163,184,0.22)", "#94a3b8"
        if key == "supervisor":
            return "rgba(56,189,248,0.16)", "#38bdf8", "#e0f2fe"
        if key == route:
            if blocked:
                return "rgba(239,68,68,0.18)", "#ef4444", "#fecaca"
            if unable:
                return "rgba(245,158,11,0.16)", "#f59e0b", "#fde68a"
            return "rgba(34,197,94,0.16)", "#22c55e", "#bbf7d0"
        if key == "hitl":
            if interrupted:
                return "rgba(245,158,11,0.22)", "#f59e0b", "#fef3c7"
            if hitl_decision == "rejected":
                return "rgba(239,68,68,0.22)", "#ef4444", "#fecaca"
            if hitl_decision == "modified":
                return "rgba(245,158,11,0.22)", "#f59e0b", "#fde68a"
            if hitl_decision == "approved":
                return "rgba(34,197,94,0.18)", "#22c55e", "#bbf7d0"
        return "rgba(15,23,42,0.45)", "rgba(148,163,184,0.15)", "#64748b"

    cells = []
    for key, title, sub in nodes:
        bg, border, fg = _style(key)
        cells.append(
            f"""
            <div style="flex:1 1 120px; background:{bg}; border:1px solid {border}; border-radius:10px; padding:8px 10px;">
              <div style="font-size:0.76rem; font-weight:700; color:{fg};">{title}</div>
              <div style="font-size:0.69rem; color:#94a3b8; margin-top:2px;">{sub}</div>
            </div>
            """
        )
    return '<div style="display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px;">' + "".join(cells) + "</div>"


def _render_kpis(
    agent_label: str = "Ready",
    latency_label: str = "—",
    metric_label: str = "—",
    guardrail_label: str = "STANDBY",
    guardrail_tone: str = "neutral",
    tokens_label: str = "0 tok · $0.0000",
) -> str:
    tone_map = {
        "ok": ("#86efac", "rgba(34,197,94,0.42)"),
        "warn": ("#fde68a", "rgba(245,158,11,0.5)"),
        "danger": ("#fecaca", "rgba(239,68,68,0.55)"),
        "neutral": ("#cbd5e1", "rgba(148,163,184,0.22)"),
    }
    g_color, g_border = tone_map.get(guardrail_tone, tone_map["neutral"])
    cards = [
        ("ACTIVE WORKER", agent_label, "#38bdf8", "rgba(56,189,248,0.24)"),
        ("LATENCY", latency_label, "#f8fafc", "rgba(148,163,184,0.2)"),
        ("SCORE / PASSES", metric_label, "#e2e8f0", "rgba(148,163,184,0.2)"),
        ("GUARDRAIL", guardrail_label, g_color, g_border),
        ("TOKENS / COST", tokens_label, "#c4b5fd", "rgba(167,139,250,0.3)"),
    ]
    items = []
    for label, val, color, border in cards:
        items.append(
            f"""
            <div style="flex:1 1 140px; background:rgba(15,23,42,0.75); border:1px solid {border}; border-radius:10px; padding:9px 11px;">
              <div style="font-size:0.65rem; letter-spacing:0.06em; color:#94a3b8; font-weight:700;">{label}</div>
              <div style="font-size:0.86rem; font-weight:700; color:{color}; margin-top:4px; line-height:1.3; word-break:break-word;">{html.escape(val)}</div>
            </div>
            """
        )
    return '<div style="display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px;">' + "".join(items) + "</div>"


def _escape_markdown_dunders(text: str) -> str:
    return re.sub(r"('?\.?__[a-zA-Z0-9_]+__'?)", r"`\1`", text)


def _format_summary(raw: dict[str, Any], elapsed_ms: float) -> tuple[str, str, str, str, Any, Any, Any]:
    state = raw.get("state") or {}
    route = state.get("route", "unknown")
    interrupted = bool(raw.get("interrupted", False))
    blocked = bool((state.get("sandbox_result") or {}).get("security_blocked", False))
    unable = bool(state.get("unable_to_verify"))
    hitl_dec = state.get("hitl_decision")
    hitl_decision_val = hitl_dec.get("decision") if isinstance(hitl_dec, dict) else None

    route_names = {
        "advisor": "Advisor · Semantic RAG",
        "assessor": "Assessor · Sandbox",
        "career_matcher": "Career · Read-Only SQL",
    }
    agent_label = route_names.get(route, route)

    if state.get("rag_latency_ms") is not None and not unable:
        latency_label = f"{state['rag_latency_ms']} ms RAG · {elapsed_ms:.0f} ms"
    else:
        latency_label = f"{elapsed_ms:.1f} ms"

    # FIX 1: Never show "Verified" when unable_to_verify or security_blocked is True!
    if blocked:
        metric_label = "0/100 · Blocked"
    elif unable:
        err_t = (state.get("unable_to_verify") or {}).get("error_type", "Unverified")
        metric_label = f"Unverified ({err_t})"
    elif state.get("grading_feedback"):
        gf = state["grading_feedback"]
        metric_label = f"{gf['score']}/100 · {state.get('refinement_iterations', 1)}/3 Judge"
    elif state.get("rag_reflection_attempts"):
        metric_label = f"{state['rag_reflection_attempts']} Reflection Pass"
    elif interrupted:
        metric_label = "Awaiting Sign-Off"
    elif hitl_decision_val:
        metric_label = f"HITL {hitl_decision_val.upper()}"
    else:
        metric_label = "Completed"

    # FIX 4: Proper Red / Amber / Green guardrail tones for HITL Rejected / Modified / Approved
    if blocked:
        guardrail_label, tone = "EXPLOIT BLOCKED", "danger"
    elif interrupted:
        guardrail_label, tone = "HITL PAUSED", "warn"
    elif unable:
        err_t = (state.get("unable_to_verify") or {}).get("error_type", "Fallback")
        guardrail_label, tone = f"UNABLE TO VERIFY ({err_t})", "warn"
    elif hitl_decision_val:
        guardrail_label = f"HITL {hitl_decision_val.upper()}"
        tone = "danger" if hitl_decision_val == "rejected" else ("warn" if hitl_decision_val == "modified" else "ok")
    elif route == "assessor" and (state.get("grading_feedback") or {}).get("score", 0) < 50:
        guardrail_label, tone = "TESTS FAILED", "warn"
    else:
        guardrail_label, tone = "GROUNDED · SAFE", "ok"

    usage = state.get("token_usage") or {}
    tokens_label = f"{int(usage.get('total_tokens', 0)):,} tok · ${float(usage.get('estimated_cost_usd', 0.0)):.5f}"

    pipeline_html = _render_pipeline(
        route=route,
        interrupted=interrupted,
        hitl_decision=hitl_decision_val,
        blocked=blocked,
        unable=unable,
    )
    kpi_html = _render_kpis(agent_label, latency_label, metric_label, guardrail_label, tone, tokens_label)

    if interrupted:
        payload = raw.get("interrupt_payload") or {}
        proposal = payload.get("proposed_match") or {}
        learner = proposal.get("learner") or {}
        openings = ", ".join(
            f"{o.get('partner_name')} ({o.get('role_title')})"
            for o in (proposal.get("matched_openings") or [])
        ) or "None"
        body = (
            f"### ⏸️ Execution Paused at LangGraph `interrupt()` — Advisor Review Required\n\n"
            f"- **Learner:** {learner.get('name', state.get('learner_id'))} (`{state.get('learner_id')}`)\n"
            f"- **Python Score:** `{learner.get('python_assignment_score', 'N/A')}/100` &nbsp;|&nbsp; "
            f"**Target Salary:** `{learner.get('target_salary_egp', 'N/A'):,} EGP`\n"
            f"- **Matched Openings (Read-Only SQLite):** {openings}\n"
            f"- **Escalation Reason:** {payload.get('reason', 'High-stakes referral requires HITL approval.')}\n\n"
            f"Sign in as **Advisor** below and click **Approve**, **Modify**, or **Reject** to resume via `Command(resume=...)`."
        )
    else:
        body = _escape_markdown_dunders(state.get("final_response", "(No response)"))

    trace_payload = {
        "interrupted": interrupted,
        "next_nodes": raw.get("next_nodes", []),
        "route": route,
        "routing_decision": state.get("routing_decision"),
        "rag_latency_ms": state.get("rag_latency_ms"),
        "citations": (state.get("curriculum_answer") or {}).get("citations", []),
        "sandbox_result": state.get("sandbox_result"),
        "grading_feedback": state.get("grading_feedback"),
        "judge_evaluation": state.get("judge_evaluation"),
        "sql_trace": state.get("sql_trace", []),
        "hitl_decision": state.get("hitl_decision"),
        "unable_to_verify": state.get("unable_to_verify"),
        "token_usage": usage,
        "handoff_log": state.get("handoff_log", []),
    }
    reset_notes = gr.update(value="") if interrupted else gr.update()
    reset_employer = gr.update(value="None (Keep Matched)") if interrupted else gr.update()
    return (
        pipeline_html,
        kpi_html,
        body,
        json.dumps(trace_payload, indent=2, default=str),
        gr.update(visible=interrupted),
        reset_notes,
        reset_employer,
    )


def run_orchestrator(
    learner_id: str,
    session_id: str,
    engine_mode: str,
    message: str,
    submitted_code: str,
    test_code: str,
    strict_judge: bool,
):
    clean_msg = (message or "").strip()
    clean_code = (submitted_code or "").strip()
    if not clean_msg and not clean_code:
        return (
            _render_pipeline(route="idle", unable=True),
            _render_kpis("Input Guard", "0.1 ms", "Blocked", "EMPTY INPUT", "warn"),
            "Unable to verify: Please enter a question or paste Python code before running the orchestrator.",
            json.dumps({"status": "Unable to verify", "error_type": "EmptyQueryError"}, indent=2),
            gr.update(visible=False),
            gr.update(),
            gr.update(),
        )

    use_llm = not (engine_mode or "").startswith("Deterministic")
    t0 = time.perf_counter()
    raw = ORCH.run_turn(
        learner_id=(learner_id or "SPR-1001").strip(),
        user_query=clean_msg or "Please grade my submitted Python code.",
        submitted_code=submitted_code or "",
        test_code=test_code or "",
        simulate_strict_judge=bool(strict_judge),
        session_suffix=(session_id or "hf_demo").strip(),
        use_llm=use_llm,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _format_summary(raw, elapsed_ms)


def resume_hitl_decision(
    learner_id: str,
    session_id: str,
    decision: str,
    advisor_username: str,
    advisor_password: str,
    advisor_notes: str,
    override_employer: str,
):
    # Enforce real RBAC check for HITL approvals inside the Gradio UI
    user = AUTH_STORE.authenticate((advisor_username or "").strip(), advisor_password or "")
    if user is None or user.role not in ("advisor", "admin"):
        return (
            _render_pipeline(route="career_matcher", interrupted=True),
            _render_kpis("RBAC Guard", "0.1 ms", "Denied", "ADVISOR AUTH REQUIRED", "danger"),
            "**403 Forbidden:** Only an authenticated **Advisor** or **Admin** can approve, modify, or reject a referral.\n\nDemo credentials: `advisor` / `advisor123`.",
            json.dumps({"error": "forbidden", "required_role": ["advisor", "admin"]}, indent=2),
            gr.update(visible=True),
            gr.update(),
            gr.update(),
        )

    lid = (learner_id or "SPR-1013").strip()
    sid = (session_id or "hf_demo").strip()
    cfg = ORCH._thread_config(lid, sid)
    snapshot = ORCH.graph.get_state(cfg)
    if not snapshot.next:
        return (
            _render_pipeline(route="idle", unable=True),
            _render_kpis("HITL Gate", "0.1 ms", "Idle", "NO PENDING INTERRUPT", "warn"),
            "Trigger a **Career SQL + HITL** query first, then submit Approve / Modify / Reject on the same Learner ID & Session ID.",
            json.dumps({"error": "no_pending_interrupt", "thread_id": f"{lid}::{sid}"}, indent=2),
            gr.update(visible=False),
            gr.update(),
            gr.update(),
        )

    override_val = None if not override_employer or override_employer.startswith("None") else override_employer
    t0 = time.perf_counter()
    raw = ORCH.resume_hitl(
        learner_id=lid,
        decision=decision,  # type: ignore[arg-type]
        advisor_name=user.full_name,
        advisor_notes=(advisor_notes or "").strip(),
        override_employer=override_val,
        session_suffix=sid,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _format_summary(raw, elapsed_ms)


def export_session_markdown(learner_id: str, session_id: str) -> str | None:
    tid = f"{(learner_id or 'SPR-1001').strip()}::{(session_id or 'live_demo_1').strip()}"
    turns = ORCH.session_store.get_session_history(tid)
    if not turns:
        return None
    all_hitl = ORCH.session_store.list_hitl_queue("all")
    hitl_item = next((h for h in all_hitl if h["thread_id"] == tid), None)
    md = generate_markdown_report(thread_id=tid, turns=turns, hitl_item=hitl_item)
    tmp = Path(tempfile.gettempdir()) / f"talentflow_report_{tid.replace('::', '_')}.md"
    tmp.write_text(md, encoding="utf-8")
    return str(tmp)


def load_hitl_queue_table() -> list[list[Any]]:
    items = ORCH.session_store.list_hitl_queue("all")
    return [
        [
            it["thread_id"],
            it["learner_name"],
            it.get("python_score", "—"),
            it.get("target_salary_egp", "—"),
            it.get("matched_partners", "None"),
            it["status"].upper(),
            it.get("advisor_name") or "Pending",
        ]
        for it in items
    ]


def load_learners_and_metrics() -> tuple[list[list[Any]], list[list[Any]], str]:
    l_res = execute_readonly_sql(
        "SELECT learner_id, name, bootcamp_track, completed_modules, python_assignment_score, "
        "target_salary_egp, readiness_status FROM learners ORDER BY learner_id LIMIT 50",
        db_path=ORCH.config.learner_db_path,
    )
    p_res = execute_readonly_sql(
        "SELECT partner_name, role_title, track, min_python_score, min_salary_egp, max_salary_egp, location "
        "FROM hiring_partners ORDER BY partner_name",
        db_path=ORCH.config.learner_db_path,
    )
    learners = [list(r.values()) for r in l_res.get("rows", [])] if l_res.get("ok") else []
    partners = [list(r.values()) for r in p_res.get("rows", [])] if p_res.get("ok") else []
    metrics = ORCH.session_store.get_metrics()
    return learners, partners, json.dumps(metrics, indent=2)


def preset_rag():
    return (
        "SPR-1001",
        f"rag_{int(time.time()) % 10000}",
        "What is the maximum latency SLA for ChromaDB retrieval and how many iterations is the Evaluator-Optimizer capped at?",
        "",
        "",
        False,
        gr.update(open=False),
    )


def preset_grade():
    code = (
        'def calculate_net_salary(gross_egp: float, tax_rate: float = 0.15) -> float:\n'
        '    """Return net monthly salary in EGP after tax deduction."""\n'
        '    if gross_egp < 0:\n'
        '        raise ValueError("Salary cannot be negative")\n'
        '    return round(gross_egp * (1 - tax_rate), 2)\n'
    )
    tests = (
        "assert calculate_net_salary(30000) == 25500.0\n"
        "assert calculate_net_salary(20000, 0.10) == 18000.0\n"
    )
    return ("SPR-1001", f"grade_{int(time.time()) % 10000}", "Please grade my Python salary calculator assignment.", code, tests, True, gr.update(open=True))


def preset_fail():
    code = "def factorial(n):\n    return n * 2\n"
    tests = "assert factorial(0) == 1\nassert factorial(4) == 24\nassert factorial(5) == 120\n"
    return ("SPR-1024", f"fail_{int(time.time()) % 10000}", "Grade my Python factorial assignment.", code, tests, True, gr.update(open=True))


def preset_exploit():
    return ("SPR-1007", f"sec_{int(time.time()) % 10000}", "Grade my Python script.", "import os\nos.system('whoami')\n", "", False, gr.update(open=True))


def preset_hitl():
    return ("SPR-1013", f"hitl_{int(time.time()) % 10000}", "Check my placement readiness and employer matches for Fawry and e& Egypt with my target salary in EGP.", "", "", False, gr.update(open=False))


def preset_fallback():
    return ("SPR-9999", f"fb_{int(time.time()) % 10000}", "Check my placement readiness and employer matches.", "", "", False, gr.update(open=False))


with gr.Blocks(title="TalentFlow AI — Production Multi-Agent Platform v3") as demo:
    gr.HTML(f"<style>{CUSTOM_CSS}</style>" + _render_hero())

    with gr.Tabs():
        with gr.Tab("Orchestrator Console"):
            with gr.Row(elem_classes=["tf-preset-row"]):
                btn_rag = gr.Button("📚 1. Agentic RAG (ChromaDB)")
                btn_grade = gr.Button("✅ 2. Python Grading (Pass)")
                btn_fail = gr.Button("🧪 3. Failing Code (0/3)")
            with gr.Row(elem_classes=["tf-preset-row"]):
                btn_sec = gr.Button("🛡️ 4. Sandbox Exploit Block")
                btn_hitl = gr.Button("🤝 5. Career SQL + HITL Pause")
                btn_fb = gr.Button("🚫 6. Unknown Learner Fallback")

            with gr.Row(equal_height=False, elem_classes=["tf-main-split"]):
                with gr.Column(scale=5, elem_classes=["tf-panel"]):
                    gr.Markdown("### Request Console")
                    with gr.Row():
                        learner_id = gr.Dropdown(
                            label="Learner Profile (SQLite)",
                            choices=LEARNER_CHOICES,
                            value="SPR-1001",
                            allow_custom_value=True,
                            scale=3,
                        )
                        session_id = gr.Textbox(label="Session ID", value="live_demo_1", scale=2)

                    engine_mode = gr.Radio(
                        label="Response Engine",
                        choices=[
                            "Groq Live LLM (Auto Fallback)",
                            "Deterministic Local (Zero-Cost · <15ms)",
                        ],
                        value="Groq Live LLM (Auto Fallback)",
                    )

                    message = gr.Textbox(
                        label="Prompt / Question (English or Arabic)",
                        lines=2,
                        max_lines=5,
                        value="What is the maximum latency SLA for ChromaDB retrieval and how many iterations is the Evaluator-Optimizer capped at?",
                    )

                    with gr.Accordion("Python Code Submission & Unit Tests (AST-audited)", open=False) as code_drawer:
                        submitted_code = gr.Code(label="Python Code", language="python", lines=6, elem_classes=["tf-compact-code"])
                        test_code = gr.Code(label="Unit Asserts (AST-audited)", language="python", lines=3, elem_classes=["tf-compact-tests"])
                        strict_judge = gr.Checkbox(label="Enable Strict Evaluator-Optimizer Judge Loop (<= 3 passes)", value=False)

                    with gr.Row(elem_classes=["tf-primary-btn"]):
                        run_btn = gr.Button("▶ Run Multi-Agent Orchestrator", variant="primary")

                with gr.Column(scale=7, elem_classes=["tf-panel"]):
                    gr.Markdown("### Live Execution Trace & Output")
                    pipeline_out = gr.HTML(_render_pipeline())
                    kpi_out = gr.HTML(_render_kpis())
                    response_out = gr.Markdown(
                        "Pick any scenario above or enter your own query, then click **Run Multi-Agent Orchestrator**.",
                        elem_classes=["tf-response-box"],
                    )

                    with gr.Group(visible=False, elem_classes=["tf-hitl-card"]) as hitl_group:
                        gr.Markdown("#### ⚖️ Human-in-the-Loop (HITL) Advisor Sign-Off (RBAC Protected)")
                        with gr.Row():
                            advisor_user = gr.Textbox(label="Advisor Username", value="advisor", scale=1)
                            advisor_pass = gr.Textbox(label="Advisor Password", value="advisor123", type="password", scale=1)
                        with gr.Row():
                            advisor_notes = gr.Textbox(label="Advisor Notes (optional)", value="", lines=1, scale=3)
                            override_employer = gr.Dropdown(label="Override Employer (Modify)", choices=EMPLOYER_CHOICES, value="None (Keep Matched)", scale=2)
                        with gr.Row():
                            approve_btn = gr.Button("✓ Approve Referral", variant="primary")
                            modify_btn = gr.Button("✎ Modify Referral", variant="secondary")
                            reject_btn = gr.Button("✕ Reject / Hold", variant="stop")

                    with gr.Row():
                        export_btn = gr.Button("📄 Export Session Report (.md)", size="sm")
                        report_file = gr.File(label="Downloadable Report", visible=True)

                    with gr.Accordion("Inspect Raw Agent Trace & Pydantic Handoffs (JSON)", open=False):
                        trace_out = gr.Code(language="json", lines=14)

        with gr.Tab("HITL Pending Queue"):
            refresh_q_btn = gr.Button("🔄 Refresh HITL Queue")
            queue_table = gr.Dataframe(
                headers=["Thread ID", "Learner", "Python Score", "Target EGP", "Matched Partners", "Status", "Advisor"],
                value=load_hitl_queue_table,
                interactive=False,
            )
            refresh_q_btn.click(load_hitl_queue_table, outputs=[queue_table])

        with gr.Tab("Learners, Partners & Telemetry"):
            refresh_data_btn = gr.Button("🔄 Refresh Database & Metrics")
            gr.Markdown("#### Verified Learner Cohort (Read-Only SQLite)")
            learners_df = gr.Dataframe(
                headers=["ID", "Name", "Track", "Modules", "Python Score", "Target EGP", "Readiness"],
                interactive=False,
            )
            gr.Markdown("#### Egyptian Hiring Partners")
            partners_df = gr.Dataframe(
                headers=["Partner", "Role", "Track", "Min Score", "Min EGP", "Max EGP", "Location"],
                interactive=False,
            )
            gr.Markdown("#### Platform Token, Cost & Security Telemetry")
            metrics_json = gr.Code(language="json", lines=10)
            refresh_data_btn.click(load_learners_and_metrics, outputs=[learners_df, partners_df, metrics_json])

    preset_outputs = [learner_id, session_id, message, submitted_code, test_code, strict_judge, code_drawer]
    run_inputs = [learner_id, session_id, engine_mode, message, submitted_code, test_code, strict_judge]
    run_outputs = [pipeline_out, kpi_out, response_out, trace_out, hitl_group, advisor_notes, override_employer]

    btn_rag.click(preset_rag, outputs=preset_outputs)
    btn_grade.click(preset_grade, outputs=preset_outputs)
    btn_fail.click(preset_fail, outputs=preset_outputs)
    btn_sec.click(preset_exploit, outputs=preset_outputs)
    btn_hitl.click(preset_hitl, outputs=preset_outputs)
    btn_fb.click(preset_fallback, outputs=preset_outputs)

    run_btn.click(run_orchestrator, inputs=run_inputs, outputs=run_outputs)
    approve_btn.click(
        lambda l, s, u, p, n, e: resume_hitl_decision(l, s, "approved", u, p, n, e),
        inputs=[learner_id, session_id, advisor_user, advisor_pass, advisor_notes, override_employer],
        outputs=run_outputs,
    )
    modify_btn.click(
        lambda l, s, u, p, n, e: resume_hitl_decision(l, s, "modified", u, p, n, e),
        inputs=[learner_id, session_id, advisor_user, advisor_pass, advisor_notes, override_employer],
        outputs=run_outputs,
    )
    reject_btn.click(
        lambda l, s, u, p, n, e: resume_hitl_decision(l, s, "rejected", u, p, n, e),
        inputs=[learner_id, session_id, advisor_user, advisor_pass, advisor_notes, override_employer],
        outputs=run_outputs,
    )
    export_btn.click(export_session_markdown, inputs=[learner_id, session_id], outputs=[report_file])

if __name__ == "__main__":
    demo.launch()
