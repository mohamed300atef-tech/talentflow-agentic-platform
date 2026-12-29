"""Unified LangGraph StateGraph Orchestrator with Persistent Checkpointing & Bilingual LLM Router.

Maps to Sprints Curriculum & Production Architecture:
- Sprint 2, Module 5: Unified LangGraph `StateGraph` with global `TypedDict` state and
  dynamic conditional routing.
- Sprint 2, Module 6: Persistent Checkpointer (`PostgresSaver` -> `SqliteSaver` -> `MemorySaver`)
  isolating and persisting each learner's session & HITL interrupts via `thread_id`.
- Sprint 2, Module 9: Standardized Pydantic `AgentHandoffMessage` contracts + live HITL
  queue and multi-turn session history persistence.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from sprints_orchestrator.agents.advisor import build_advisor_node
from sprints_orchestrator.agents.assessor import (
    assessor_judge_node,
    assessor_worker_node,
    route_after_judge,
)
from sprints_orchestrator.agents.career_matcher import build_career_matcher_node
from sprints_orchestrator.agents.hitl import hitl_review_node
from sprints_orchestrator.config import DEFAULT_CONFIG, OrchestratorConfig
from sprints_orchestrator.db_setup import initialize_sqlite_db
from sprints_orchestrator.llm import (
    call_groq_json,
    empty_token_usage,
    is_groq_enabled,
)
from sprints_orchestrator.persistence import SessionStore, create_checkpointer
from sprints_orchestrator.rag.vectorstore import SprintsCurriculumVectorStore
from sprints_orchestrator.schemas import AgentHandoffMessage, RoutingDecision
from sprints_orchestrator.state import OrchestratorState


CAREER_KEYWORDS = (
    "salary",
    "egp",
    "placement",
    "employer",
    "fawry",
    "swvl",
    "vodafone",
    "e&",
    "etisalat",
    "job",
    "hire",
    "hiring",
    "ready",
    "readiness",
    "career",
    "match",
    "referral",
    # Arabic career / salary / employer keywords
    "راتب",
    "مرتب",
    "توظيف",
    "وظيف",
    "شرك",
    "فوري",
    "سويفل",
    "فودافون",
    "اتصالات",
    "ترشيح",
    "جاهز للعمل",
    "جاهز للتوظيف",
)

ASSESSOR_KEYWORDS = (
    "grade my",
    "grade this",
    "evaluate my code",
    "submit python",
    "صحح الكود",
    "قيم الكود",
    "تقييم الكود",
    "اختبر الكود",
)

CURRICULUM_OVERRIDE_KEYWORDS = (
    "sprint 1",
    "sprint 2",
    "module ",
    "curriculum",
    "syllabus",
    "chromadb",
    "langgraph",
    "memorysaver",
    "evaluator-optimizer",
    "المنهج",
    "سبرنت",
)


def classify_intent_deterministic(user_query: str, submitted_code: str = "") -> RoutingDecision:
    """Deterministic bilingual intent classifier (English & Arabic) used offline or as fallback."""
    q = user_query.lower()
    if submitted_code.strip() or any(k in q for k in ASSESSOR_KEYWORDS):
        return RoutingDecision(
            target_agent="assessor",
            confidence=0.96,
            rationale="Learner submitted Python code or requested automated assignment grading.",
            requires_hitl=False,
        )

    # Disambiguate general curriculum questions mentioning Sprint policies vs personal placement requests
    has_personal_pronoun = any(
        tok in q for tok in ("my ", "am i ", "for me", "مرتبي", "راتبي", "توظيفي", "ملفي", "جاهزيتي")
    )
    is_curriculum_doc_q = any(k in q for k in CURRICULUM_OVERRIDE_KEYWORDS)

    if any(k in q for k in CAREER_KEYWORDS) and (has_personal_pronoun or not is_curriculum_doc_q):
        return RoutingDecision(
            target_agent="career_matcher",
            confidence=0.94,
            rationale="Request involves learner placement readiness, EGP salary, or Egyptian hiring partners.",
            requires_hitl=True,
        )
    return RoutingDecision(
        target_agent="advisor",
        confidence=0.92,
        rationale="Request pertains to Sprints bootcamp curriculum, modules, or architecture concepts.",
        requires_hitl=False,
    )


def classify_intent(
    user_query: str,
    submitted_code: str = "",
    *,
    use_llm: bool = False,
) -> tuple[RoutingDecision, dict[str, Any]]:
    """Classify learner intent using Groq structured JSON routing when enabled, with deterministic fallback."""
    # Code submission always routes deterministically to the sandboxed assessor (zero LLM latency needed)
    if submitted_code.strip():
        return classify_intent_deterministic(user_query, submitted_code), empty_token_usage()

    if use_llm and is_groq_enabled() and user_query.strip():
        parsed, usage = call_groq_json(
            system_prompt=(
                "You are the TalentFlow AI Orchestrator Router in Cairo. Classify the learner's "
                "message (in Arabic or English) into exactly one target_agent:\n"
                "- 'advisor': curriculum, Sprint 1/2 concepts, LangGraph, RAG, sandbox architecture, or off-topic questions.\n"
                "- 'assessor': learner explicitly asking to grade/evaluate their Python code submission.\n"
                "- 'career_matcher': learner checking their own placement readiness, EGP salary match, "
                "or referrals to Egyptian employers (Fawry, e& Egypt, Swvl, Vodafone Egypt).\n"
                'Return ONLY JSON: {"target_agent": "advisor"|"assessor"|"career_matcher", '
                '"confidence": 0.0-1.0, "rationale": "short reason", "requires_hitl": bool}.'
            ),
            user_prompt=f"Learner message: {user_query}",
            temperature=0.0,
            max_tokens=180,
        )
        if parsed and parsed.get("target_agent") in ("advisor", "assessor", "career_matcher"):
            try:
                target = parsed["target_agent"]
                decision = RoutingDecision(
                    target_agent=target,
                    confidence=max(0.0, min(1.0, float(parsed.get("confidence", 0.9)))),
                    rationale=str(parsed.get("rationale") or f"LLM routed to {target}."),
                    requires_hitl=bool(target == "career_matcher"),
                )
                return decision, usage
            except Exception:
                pass
        return classify_intent_deterministic(user_query, submitted_code), usage

    return classify_intent_deterministic(user_query, submitted_code), empty_token_usage()


def orchestrator_router_node(state: OrchestratorState) -> dict[str, Any]:
    """Supervisor node that classifies intent and dispatches a typed Pydantic handoff."""
    learner_id = state.get("learner_id", "SPR-1001")
    user_query = state.get("user_query", "")
    submitted_code = state.get("submitted_code", "")
    use_llm = bool(state.get("use_llm", True))
    handoffs = list(state.get("handoff_log", []))

    decision, router_usage = classify_intent(
        user_query=user_query,
        submitted_code=submitted_code,
        use_llm=use_llm,
    )
    task_map: dict[str, Literal["curriculum_query", "code_assessment", "career_matching"]] = {
        "advisor": "curriculum_query",
        "assessor": "code_assessment",
        "career_matcher": "career_matching",
    }

    handoff = AgentHandoffMessage(
        sender="orchestrator",
        recipient=decision.target_agent,
        task_type=task_map[decision.target_agent],
        learner_id=learner_id,
        payload={
            "query": user_query,
            "has_code": bool(submitted_code.strip()),
            "confidence": decision.confidence,
            "router_mode": "llm" if router_usage.get("llm_calls", 0) > 0 else "deterministic",
        },
        status="dispatched",
    )
    handoffs.append(handoff.model_dump())

    return {
        "route": decision.target_agent,
        "routing_decision": decision.model_dump(),
        "handoff_log": handoffs,
        "refinement_iterations": 0,
        "unable_to_verify": None,
        "hitl_required": decision.requires_hitl,
        "token_usage": router_usage,
    }


def route_from_orchestrator(state: OrchestratorState) -> Literal["advisor", "assessor_worker", "career_matcher"]:
    """Dynamic conditional edge routing from Orchestrator to the chosen Worker node."""
    target = state.get("route", "advisor")
    if target == "assessor":
        return "assessor_worker"
    if target == "career_matcher":
        return "career_matcher"
    return "advisor"


def route_after_career_matcher(state: OrchestratorState) -> Literal["hitl_review", "end"]:
    """Route verified career proposals through HITL interrupt; end immediately on DB fallback."""
    if state.get("hitl_required") and not state.get("unable_to_verify"):
        return "hitl_review"
    return "end"


def build_orchestrator_graph(
    config: OrchestratorConfig = DEFAULT_CONFIG,
    checkpointer: Any | None = None,
    vectorstore: SprintsCurriculumVectorStore | None = None,
):
    """Build and compile the unified Sprints LangGraph StateGraph with persistent checkpointing."""
    if not config.learner_db_path.exists() and config.learner_csv_path.exists():
        initialize_sqlite_db(config.learner_csv_path, config.learner_db_path)

    vs = vectorstore or SprintsCurriculumVectorStore(config=config)
    vs.ensure_indexed()

    if checkpointer is None:
        memory, _ = create_checkpointer(
            sqlite_path=config.checkpoint_db_path,
            backend_override=config.checkpointer_backend,
        )
    else:
        memory = checkpointer

    graph = StateGraph(OrchestratorState)
    graph.add_node("orchestrator_router", orchestrator_router_node)
    graph.add_node("advisor", build_advisor_node(vs, config=config))
    graph.add_node("assessor_worker", assessor_worker_node)
    graph.add_node("assessor_judge", assessor_judge_node)
    graph.add_node("career_matcher", build_career_matcher_node(db_path=config.learner_db_path))
    graph.add_node("hitl_review", hitl_review_node)

    graph.add_edge(START, "orchestrator_router")
    graph.add_conditional_edges(
        "orchestrator_router",
        route_from_orchestrator,
        {
            "advisor": "advisor",
            "assessor_worker": "assessor_worker",
            "career_matcher": "career_matcher",
        },
    )
    graph.add_edge("advisor", END)

    # Evaluator-Optimizer cycle capped at 3 iterations
    graph.add_edge("assessor_worker", "assessor_judge")
    graph.add_conditional_edges(
        "assessor_judge",
        lambda s: route_after_judge(s, config=config),
        {
            "assessor_worker": "assessor_worker",
            "end": END,
        },
    )

    # Career Matcher -> HITL interrupt gate -> END
    graph.add_conditional_edges(
        "career_matcher",
        route_after_career_matcher,
        {
            "hitl_review": "hitl_review",
            "end": END,
        },
    )
    graph.add_edge("hitl_review", END)

    return graph.compile(checkpointer=memory)


class SprintsOrchestratorApp:
    """High-level application wrapper managing persistent checkpointer threads & HITL queue."""

    def __init__(
        self,
        config: OrchestratorConfig = DEFAULT_CONFIG,
        *,
        checkpointer_backend: str | None = None,
    ) -> None:
        self.config = config
        self.checkpointer, self.checkpointer_backend = create_checkpointer(
            sqlite_path=config.checkpoint_db_path,
            backend_override=checkpointer_backend or config.checkpointer_backend,
        )
        self.session_store = SessionStore(db_path=config.platform_state_db_path)
        self.vectorstore = SprintsCurriculumVectorStore(config=config)
        self.vectorstore.ensure_indexed()
        self.graph = build_orchestrator_graph(
            config=config,
            checkpointer=self.checkpointer,
            vectorstore=self.vectorstore,
        )

    def _thread_config(self, learner_id: str, session_suffix: str = "default") -> dict[str, Any]:
        return {"configurable": {"thread_id": f"{learner_id}::{session_suffix}"}}

    def run_turn(
        self,
        learner_id: str,
        user_query: str,
        submitted_code: str = "",
        test_code: str = "",
        simulate_strict_judge: bool = False,
        session_suffix: str = "default",
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """Execute a single learner turn inside an isolated persistent thread."""
        t0 = time.perf_counter()
        cfg = self._thread_config(learner_id, session_suffix)
        thread_id = f"{learner_id}::{session_suffix}"
        payload: OrchestratorState = {
            "messages": [HumanMessage(content=user_query)],
            "learner_id": learner_id,
            "user_query": user_query,
            "submitted_code": submitted_code,
            "test_code": test_code,
            "simulate_strict_judge": simulate_strict_judge,
            "use_llm": use_llm,
        }
        result = self.graph.invoke(payload, config=cfg)
        state_snapshot = self.graph.get_state(cfg)
        interrupted = bool(state_snapshot.next)
        interrupt_payload = (
            state_snapshot.tasks[0].interrupts[0].value
            if interrupted and state_snapshot.tasks and state_snapshot.tasks[0].interrupts
            else None
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Persist conversation turn & HITL queue entry
        try:
            grading = result.get("grading_feedback") or {}
            sandbox = result.get("sandbox_result") or {}
            self.session_store.record_turn(
                thread_id=thread_id,
                learner_id=learner_id,
                session_id=session_suffix,
                user_message=user_query,
                submitted_code=submitted_code,
                route=result.get("route", "unknown"),
                interrupted=interrupted,
                final_response=result.get("final_response", "")
                or (f"[HITL PAUSED] {interrupt_payload.get('reason', '')}" if interrupt_payload else ""),
                score=grading.get("score") if grading else None,
                security_blocked=bool(sandbox.get("security_blocked", False)),
                unable_to_verify=bool(result.get("unable_to_verify")),
                token_usage=result.get("token_usage"),
                latency_ms=elapsed_ms,
                metadata={
                    "citations": (result.get("curriculum_answer") or {}).get("citations", []),
                    "refinement_iterations": result.get("refinement_iterations"),
                    "rag_latency_ms": result.get("rag_latency_ms"),
                },
            )
            if interrupted and isinstance(interrupt_payload, dict):
                self.session_store.enqueue_hitl(
                    thread_id=thread_id,
                    learner_id=learner_id,
                    session_id=session_suffix,
                    interrupt_payload=interrupt_payload,
                )
        except Exception as exc:
            print(f"[persistence] Non-fatal history write warning: {exc}", flush=True)

        return {
            "interrupted": interrupted,
            "next_nodes": list(state_snapshot.next),
            "interrupt_payload": interrupt_payload,
            "state": result,
        }

    def resume_hitl(
        self,
        learner_id: str,
        decision: Literal["approved", "rejected", "modified"],
        advisor_name: str = "Mohamed Atef El-Sayed",
        advisor_notes: str = "",
        override_employer: str | None = None,
        session_suffix: str = "default",
    ) -> dict[str, Any]:
        """Resume a paused HITL interrupt thread with a human advisor's decision."""
        t0 = time.perf_counter()
        cfg = self._thread_config(learner_id, session_suffix)
        thread_id = f"{learner_id}::{session_suffix}"
        resume_cmd = Command(
            resume={
                "decision": decision,
                "advisor_name": advisor_name,
                "advisor_notes": advisor_notes,
                "override_employer": override_employer,
            }
        )
        result = self.graph.invoke(resume_cmd, config=cfg)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        try:
            self.session_store.resolve_hitl(
                thread_id=thread_id,
                decision=decision,
                advisor_name=advisor_name,
                advisor_notes=advisor_notes,
                override_employer=override_employer,
            )
            self.session_store.record_turn(
                thread_id=thread_id,
                learner_id=learner_id,
                session_id=session_suffix,
                user_message=f"[HITL {decision.upper()} by {advisor_name}] {advisor_notes}".strip(),
                submitted_code="",
                route="hitl_review",
                interrupted=False,
                final_response=result.get("final_response", ""),
                score=None,
                security_blocked=False,
                unable_to_verify=False,
                token_usage=empty_token_usage(),
                latency_ms=elapsed_ms,
                metadata={"hitl_decision": result.get("hitl_decision")},
            )
        except Exception as exc:
            print(f"[persistence] Non-fatal HITL resolution log warning: {exc}", flush=True)

        return {"interrupted": False, "state": result}
