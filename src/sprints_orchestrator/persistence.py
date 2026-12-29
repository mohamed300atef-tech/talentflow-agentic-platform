"""Persistent Checkpointer Factory (Postgres / SQLite / Memory) & Platform Session Store.

Upgrades LangGraph state persistence from volatile in-memory `MemorySaver` to:
- **PostgreSQL (`PostgresSaver`)** when `DATABASE_URL` / `POSTGRES_URI` is configured and
  `langgraph-checkpoint-postgres` is installed (multi-worker / Kubernetes ready).
- **SQLite (`SqliteSaver`)** by default (persisted in `data/checkpoints.sqlite`), so
  paused HITL interrupts and multi-turn threads survive container restarts automatically.
- **MemorySaver** fallback when explicitly requested (`CHECKPOINTER_BACKEND=memory`) or
  when optional checkpoint drivers are absent.

Also maintains a structured SQLite `SessionStore` for:
- Multi-turn conversation history (`sessions` & `conversation_turns`)
- Live Human-in-the-Loop Pending Queue (`hitl_queue`)
- Immutable Governance & Admin Audit Log (`audit_log`)
- Token & Cost Observability Telemetry (`metrics`)
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from sprints_orchestrator.config import DEFAULT_CONFIG


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_checkpointer(
    *,
    sqlite_path: Path | None = None,
    backend_override: str | None = None,
) -> tuple[Any, str]:
    """Instantiate the best available LangGraph checkpointer (Postgres -> SQLite -> Memory).

    Returns:
        Tuple of `(checkpointer_instance, backend_name)`.
    """
    requested = (backend_override or os.getenv("CHECKPOINTER_BACKEND", "auto")).strip().lower()
    pg_uri = (os.getenv("DATABASE_URL") or os.getenv("POSTGRES_URI") or "").strip()

    if requested == "memory":
        return MemorySaver(), "memory"

    # 1. PostgreSQL Checkpointer (Production Multi-Worker)
    if requested in ("postgres", "postgresql") or (requested == "auto" and pg_uri.startswith(("postgres://", "postgresql://"))):
        if pg_uri:
            try:
                from langgraph.checkpoint.postgres import PostgresSaver  # type: ignore[import-not-found]
                import psycopg  # type: ignore[import-not-found]

                conn = psycopg.connect(pg_uri, autocommit=True)
                saver = PostgresSaver(conn)
                saver.setup()
                return saver, "postgres"
            except Exception as exc:
                print(f"[persistence] PostgresSaver unavailable ({type(exc).__name__}); falling back to SQLite.", flush=True)

    # 2. Persistent SQLite Checkpointer (Survives restarts, single-node / Docker / HF Spaces)
    if requested in ("auto", "sqlite"):
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver  # type: ignore[import-not-found]

            target = sqlite_path or (DEFAULT_CONFIG.project_root / "data" / "checkpoints.sqlite")
            target.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(target), check_same_thread=False)
            saver = SqliteSaver(conn)
            saver.setup()
            return saver, "sqlite"
        except Exception as exc:
            print(f"[persistence] SqliteSaver unavailable ({type(exc).__name__}); falling back to MemorySaver.", flush=True)

    return MemorySaver(), "memory"


class SessionStore:
    """Persistent SQLite store for multi-turn chat history, HITL queue, audit logs, and telemetry."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (DEFAULT_CONFIG.project_root / "data" / "platform_state.sqlite")
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    learner_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    user_message TEXT NOT NULL,
                    submitted_code TEXT DEFAULT '',
                    route TEXT NOT NULL,
                    interrupted INTEGER NOT NULL DEFAULT 0,
                    final_response TEXT NOT NULL,
                    score INTEGER,
                    security_blocked INTEGER NOT NULL DEFAULT 0,
                    unable_to_verify INTEGER NOT NULL DEFAULT 0,
                    model_used TEXT,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_turns_thread ON conversation_turns(thread_id, turn_id);

                CREATE TABLE IF NOT EXISTS hitl_queue (
                    thread_id TEXT PRIMARY KEY,
                    learner_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    learner_name TEXT NOT NULL,
                    bootcamp_track TEXT DEFAULT '',
                    python_score INTEGER,
                    target_salary_egp INTEGER,
                    matched_partners TEXT DEFAULT '',
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    decision TEXT,
                    advisor_name TEXT,
                    advisor_notes TEXT,
                    override_employer TEXT,
                    proposal_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor TEXT NOT NULL,
                    role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def record_turn(
        self,
        *,
        thread_id: str,
        learner_id: str,
        session_id: str,
        user_message: str,
        submitted_code: str,
        route: str,
        interrupted: bool,
        final_response: str,
        score: int | None,
        security_blocked: bool,
        unable_to_verify: bool,
        token_usage: dict[str, Any] | None,
        latency_ms: float,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        usage = token_usage or {}
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO conversation_turns (
                    thread_id, learner_id, session_id, user_message, submitted_code,
                    route, interrupted, final_response, score, security_blocked,
                    unable_to_verify, model_used, prompt_tokens, completion_tokens,
                    total_tokens, estimated_cost_usd, latency_ms, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    learner_id,
                    session_id,
                    user_message,
                    submitted_code or "",
                    route,
                    int(interrupted),
                    final_response,
                    score,
                    int(security_blocked),
                    int(unable_to_verify),
                    usage.get("model"),
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                    int(usage.get("total_tokens", 0)),
                    float(usage.get("estimated_cost_usd", 0.0)),
                    round(float(latency_ms), 2),
                    json.dumps(metadata or {}, default=str),
                    _utc_now(),
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def enqueue_hitl(
        self,
        *,
        thread_id: str,
        learner_id: str,
        session_id: str,
        interrupt_payload: dict[str, Any],
    ) -> None:
        proposal = interrupt_payload.get("proposed_match") or {}
        learner = proposal.get("learner") or {}
        openings = proposal.get("matched_openings") or []
        partners = ", ".join(o.get("partner_name", "") for o in openings if o.get("partner_name")) or "None"
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO hitl_queue (
                    thread_id, learner_id, session_id, learner_name, bootcamp_track,
                    python_score, target_salary_egp, matched_partners, reason,
                    status, decision, advisor_name, advisor_notes, override_employer,
                    proposal_json, created_at, resolved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', NULL, NULL, NULL, NULL, ?, ?, NULL)
                """,
                (
                    thread_id,
                    learner_id,
                    session_id,
                    str(learner.get("name") or learner_id),
                    str(learner.get("bootcamp_track") or ""),
                    learner.get("python_assignment_score"),
                    learner.get("target_salary_egp"),
                    partners,
                    str(interrupt_payload.get("reason") or "Human advisor approval required."),
                    json.dumps(proposal, default=str),
                    _utc_now(),
                ),
            )
            conn.commit()

    def resolve_hitl(
        self,
        *,
        thread_id: str,
        decision: str,
        advisor_name: str,
        advisor_notes: str,
        override_employer: str | None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE hitl_queue
                SET status = ?, decision = ?, advisor_name = ?, advisor_notes = ?,
                    override_employer = ?, resolved_at = ?
                WHERE thread_id = ?
                """,
                (
                    decision,
                    decision,
                    advisor_name,
                    advisor_notes,
                    override_employer,
                    _utc_now(),
                    thread_id,
                ),
            )
            conn.commit()

    def list_hitl_queue(self, status_filter: str | None = "pending") -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if status_filter and status_filter != "all":
                rows = conn.execute(
                    "SELECT * FROM hitl_queue WHERE status = ? ORDER BY created_at DESC LIMIT 100",
                    (status_filter,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM hitl_queue ORDER BY created_at DESC LIMIT 100"
                ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            try:
                item["proposal"] = json.loads(item.pop("proposal_json", "{}"))
            except Exception:
                item["proposal"] = {}
            results.append(item)
        return results

    def list_sessions(self, *, learner_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if learner_id:
                rows = conn.execute(
                    """
                    SELECT thread_id, learner_id, session_id,
                           COUNT(*) AS turn_count,
                           MAX(created_at) AS last_activity,
                           SUM(total_tokens) AS total_tokens,
                           ROUND(SUM(estimated_cost_usd), 6) AS total_cost_usd
                    FROM conversation_turns
                    WHERE learner_id = ?
                    GROUP BY thread_id
                    ORDER BY last_activity DESC
                    LIMIT ?
                    """,
                    (learner_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT thread_id, learner_id, session_id,
                           COUNT(*) AS turn_count,
                           MAX(created_at) AS last_activity,
                           SUM(total_tokens) AS total_tokens,
                           ROUND(SUM(estimated_cost_usd), 6) AS total_cost_usd
                    FROM conversation_turns
                    GROUP BY thread_id
                    ORDER BY last_activity DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_session_history(self, thread_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM conversation_turns WHERE thread_id = ? ORDER BY turn_id ASC",
                (thread_id,),
            ).fetchall()
        turns: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["interrupted"] = bool(d["interrupted"])
            d["security_blocked"] = bool(d["security_blocked"])
            d["unable_to_verify"] = bool(d["unable_to_verify"])
            try:
                d["metadata"] = json.loads(d.pop("metadata_json", "{}"))
            except Exception:
                d["metadata"] = {}
            turns.append(d)
        return turns

    def record_audit(self, *, actor: str, role: str, action: str, target: str, details: dict[str, Any] | None = None) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO audit_log (actor, role, action, target, details_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (actor, role, action, target, json.dumps(details or {}, default=str), _utc_now()),
            )
            conn.commit()

    def get_metrics(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            agg = conn.execute(
                """
                SELECT COUNT(*) AS total_turns,
                       COUNT(DISTINCT thread_id) AS total_sessions,
                       COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens,
                       COALESCE(SUM(total_tokens), 0) AS total_tokens,
                       COALESCE(ROUND(SUM(estimated_cost_usd), 6), 0.0) AS total_estimated_cost_usd,
                       COALESCE(SUM(security_blocked), 0) AS exploits_blocked,
                       COALESCE(ROUND(AVG(latency_ms), 2), 0.0) AS avg_latency_ms
                FROM conversation_turns
                """
            ).fetchone()
            pending_hitl = conn.execute(
                "SELECT COUNT(*) FROM hitl_queue WHERE status = 'pending'"
            ).fetchone()[0]
            resolved_hitl = conn.execute(
                "SELECT COUNT(*) FROM hitl_queue WHERE status != 'pending'"
            ).fetchone()[0]
        return {
            **dict(agg),
            "pending_hitl_count": int(pending_hitl),
            "resolved_hitl_count": int(resolved_hitl),
        }
