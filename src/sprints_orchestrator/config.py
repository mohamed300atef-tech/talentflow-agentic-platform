"""Central configuration for the Sprints Multi-Agent AI Orchestrator.

Maps to Sprints Curriculum:
- Sprint 1, Module 1: ChromaDB persistence, chunking, semantic/multilingual embeddings & <1000ms SLA.
- Sprint 1, Module 4: Sandboxed Python REPL timeout and output limits.
- Sprint 2, Module 8: Evaluator-Optimizer hard cap (MAX_REFINEMENT_ITERATIONS = 3).
- Production Extensions: Persistent Checkpointer (Postgres/SQLite), RBAC Auth, Rate Limiting.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CURRICULUM_DIR = DATA_DIR / "curriculum"
LEARNER_CSV_PATH = DATA_DIR / "sprints_learner_db.csv"
LEARNER_DB_PATH = DATA_DIR / "sprints_learner_db.sqlite"
CHROMA_PERSIST_DIR = DATA_DIR / "chroma_db"
CHECKPOINT_DB_PATH = DATA_DIR / "checkpoints.sqlite"
PLATFORM_STATE_DB_PATH = DATA_DIR / "platform_state.sqlite"


@dataclass(frozen=True)
class OrchestratorConfig:
    """Immutable runtime configuration for the Sprints Orchestrator."""

    project_root: Path = PROJECT_ROOT
    curriculum_dir: Path = CURRICULUM_DIR
    learner_csv_path: Path = LEARNER_CSV_PATH
    learner_db_path: Path = LEARNER_DB_PATH
    chroma_persist_dir: Path = CHROMA_PERSIST_DIR
    chroma_collection_name: str = "sprints_curriculum_v1"
    checkpoint_db_path: Path = CHECKPOINT_DB_PATH
    platform_state_db_path: Path = PLATFORM_STATE_DB_PATH

    # Sprint 1 Module 1: RAG chunking, semantic embeddings & SLA
    chunk_size: int = 850
    chunk_overlap: int = 120
    rag_top_k: int = 4
    rag_latency_sla_ms: float = 1000.0
    rag_max_rewrites: int = 2
    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "auto")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )

    # Sprint 1 Module 4: Python REPL sandbox limits
    repl_timeout_seconds: float = 3.0
    repl_max_output_chars: int = 4000

    # Sprint 2 Module 8: Evaluator-Optimizer strict iteration cap
    max_refinement_iterations: int = 3

    # Persistence backend: auto (postgres -> sqlite -> memory) | postgres | sqlite | memory
    checkpointer_backend: str = os.getenv("CHECKPOINTER_BACKEND", "auto")

    # Live Groq LLM configuration (loaded from .env; falls back cleanly when offline)
    groq_api_key: str | None = os.getenv("GROQ_API_KEY")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


DEFAULT_CONFIG = OrchestratorConfig()
