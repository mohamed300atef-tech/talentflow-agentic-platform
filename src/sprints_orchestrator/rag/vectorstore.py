"""Document Ingestion and Vectorization Pipeline using ChromaDB + Multilingual Semantic Embeddings.

Supports three pluggable embedding engines (configured via `EMBEDDING_BACKEND`):
1. `semantic` (`SentenceTransformerEmbeddingFunction`): True 384-dim multilingual neural
   embeddings (`paraphrase-multilingual-MiniLM-L12-v2` by default) supporting Arabic & English
   natively when `sentence-transformers` is installed.
2. `openai` (`OpenAICompatibleEmbeddingFunction`): Remote embeddings via any OpenAI-compatible
   `/v1/embeddings` API (`EMBEDDING_API_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`).
3. `fast` (`SprintsFastEmbeddingFunction`): Upgraded Unicode/Arabic-aware word + character
   n-gram hashing embedder for sub-10ms deterministic offline execution.

In `auto` mode (default), attempts local cached `SentenceTransformer` first (zero network
delay, or downloads if `TALENTFLOW_DOWNLOAD_EMBEDDINGS=true`), falling back transparently
to the multilingual-tokenized `SprintsFastEmbeddingFunction`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from sprints_orchestrator.config import DEFAULT_CONFIG, OrchestratorConfig

try:
    import chromadb  # type: ignore[import-untyped]

    _CHROMADB_AVAILABLE = True
except Exception:
    chromadb = None  # type: ignore[assignment]
    _CHROMADB_AVAILABLE = False


_ST_MODEL_CACHE: dict[str, Any] = {}

# Arabic normalization table (alef variants, taa marbuta, alef maqsura, diacritics)
_ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]")
_ARABIC_NORM_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ة": "ه",
        "ى": "ي",
        "ؤ": "و",
        "ئ": "ي",
    }
)


def normalize_multilingual_text(text: str) -> str:
    """Normalize Arabic diacritics/variants and lowercase Latin text for consistent indexing."""
    cleaned = _ARABIC_DIACRITICS.sub("", text.lower())
    return cleaned.translate(_ARABIC_NORM_MAP)


class SprintsFastEmbeddingFunction:
    """Unicode & Arabic-aware deterministic n-gram hashing embedder for sub-10ms retrieval.

    Produces L2-normalized 384-dim dense vectors combining word unigrams, bigrams, and
    character 3-grams across both Latin and Arabic scripts.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.backend_id = "fast-multilingual-hash"
        self.model_id = f"sprints-multilingual-hash-{dim}d"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        norm_text = normalize_multilingual_text(text)
        tokens = re.findall(r"[^\W_]+", norm_text, flags=re.UNICODE)
        if not tokens:
            return vec

        features: list[tuple[str, float]] = [(t, 1.0) for t in tokens]
        features.extend((f"{tokens[i]}_{tokens[i + 1]}", 1.5) for i in range(len(tokens) - 1))
        # Character 3-grams enable morphological matching for Arabic & English inflections
        for tok in tokens:
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append((f"c3:{tok[i : i + 3]}", 0.35))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def __call__(self, input: list[str]) -> list[list[float]]:
        return [self._embed_one(doc) for doc in input]

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    def embed_documents(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "sprints_fast_hashing"

    def get_config(self) -> dict[str, Any]:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "SprintsFastEmbeddingFunction":
        return SprintsFastEmbeddingFunction(dim=int(config.get("dim", 384)))

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]

    def is_legacy(self) -> bool:
        return False


class SentenceTransformerEmbeddingFunction:
    """True multilingual neural semantic embedder powered by `sentence-transformers`."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        *,
        local_files_only: bool = False,
    ) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

        self.model_id = model_name
        self.backend_id = "semantic-sentence-transformers"
        cache_key = f"{model_name}::local={local_files_only}"
        if cache_key not in _ST_MODEL_CACHE:
            _ST_MODEL_CACHE[cache_key] = SentenceTransformer(
                model_name,
                local_files_only=local_files_only,
            )
        self._model = _ST_MODEL_CACHE[cache_key]

    def __call__(self, input: list[str]) -> list[list[float]]:
        vectors = self._model.encode(input, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    def embed_documents(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "sprints_sentence_transformers"

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self.model_id}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "SentenceTransformerEmbeddingFunction":
        return SentenceTransformerEmbeddingFunction(
            model_name=str(
                config.get(
                    "model_name",
                    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                )
            )
        )

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]

    def is_legacy(self) -> bool:
        return False


class OpenAICompatibleEmbeddingFunction:
    """Remote neural semantic embedder calling any OpenAI-compatible `/embeddings` endpoint."""

    def __init__(
        self,
        api_url: str,
        api_key: str,
        model_name: str = "text-embedding-3-small",
        timeout: float = 12.0,
    ) -> None:
        self.api_url = api_url
        self.api_key = api_key
        self.model_id = model_name
        self.timeout = timeout
        self.backend_id = "semantic-openai-api"

    def __call__(self, input: list[str]) -> list[list[float]]:
        resp = httpx.post(
            self.api_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self.model_id, "input": input},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json().get("data") or []
        return [item["embedding"] for item in sorted(data, key=lambda x: x.get("index", 0))]

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    def embed_documents(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "sprints_openai_embeddings"

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self.model_id}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "OpenAICompatibleEmbeddingFunction":
        return OpenAICompatibleEmbeddingFunction(
            api_url=os.getenv("EMBEDDING_API_URL", "https://api.openai.com/v1/embeddings"),
            api_key=os.getenv("EMBEDDING_API_KEY", ""),
            model_name=str(config.get("model_name", "text-embedding-3-small")),
        )

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]

    def is_legacy(self) -> bool:
        return False


class ChromaONNXEmbeddingFunction:
    """Lightweight neural semantic embedder using ChromaDB's built-in ONNX all-MiniLM-L6-v2.

    Provides genuine 384-dim transformer semantic embeddings on CPU (~15-30ms/query) using
    the `onnxruntime` already bundled with ChromaDB — zero PyTorch bloat (~79MB vs ~2.5GB).
    """

    def __init__(self, *, local_files_only: bool = False) -> None:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2  # type: ignore[import-untyped]

        self.model_id = "all-MiniLM-L6-v2 (ONNX)"
        self.backend_id = "semantic-onnx-minilm"
        cache_dir = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
        if local_files_only and not (cache_dir / "onnx" / "model.onnx").exists():
            raise FileNotFoundError("ONNX MiniLM model not cached locally yet.")
        self._inner = ONNXMiniLM_L6_V2()

    def __call__(self, input: list[str]) -> list[list[float]]:
        vecs = self._inner(input)
        return [list(map(float, v)) for v in vecs]

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    def embed_documents(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "sprints_onnx_minilm"

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self.model_id}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "ChromaONNXEmbeddingFunction":
        return ChromaONNXEmbeddingFunction(local_files_only=False)

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]

    def is_legacy(self) -> bool:
        return False


def resolve_embedding_function(config: OrchestratorConfig) -> tuple[Any, str]:
    """Select the active embedding engine and return `(embedder, collection_suffix)`.

    Priority order in `auto` mode:
    1. Cached `SentenceTransformer` multilingual model (if installed & cached/enabled)
    2. Built-in ChromaDB ONNX `all-MiniLM-L6-v2` (zero-PyTorch neural embeddings, if cached/enabled)
    3. Upgraded Arabic + English `SprintsFastEmbeddingFunction` (<5ms offline fallback)
    """
    requested = (os.getenv("EMBEDDING_BACKEND") or config.embedding_backend or "auto").strip().lower()
    model_name = (os.getenv("EMBEDDING_MODEL") or config.embedding_model).strip()
    allow_download = os.getenv("TALENTFLOW_DOWNLOAD_EMBEDDINGS", "false").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    if requested == "openai" and os.getenv("EMBEDDING_API_KEY", "").strip():
        api_url = os.getenv("EMBEDDING_API_URL", "https://api.openai.com/v1/embeddings").strip()
        return (
            OpenAICompatibleEmbeddingFunction(
                api_url=api_url,
                api_key=os.getenv("EMBEDDING_API_KEY", "").strip(),
                model_name=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip(),
            ),
            "openai",
        )

    if requested in ("onnx", "minilm"):
        try:
            return ChromaONNXEmbeddingFunction(local_files_only=False), "onnx"
        except Exception as exc:
            print(
                f"[rag] ONNX MiniLM unavailable ({type(exc).__name__}); falling back to fast multilingual embedder.",
                flush=True,
            )

    if requested in ("semantic", "sentence-transformers", "neural"):
        try:
            return (
                SentenceTransformerEmbeddingFunction(
                    model_name=model_name,
                    local_files_only=False,
                ),
                "semantic",
            )
        except Exception:
            try:
                return ChromaONNXEmbeddingFunction(local_files_only=False), "onnx"
            except Exception as exc:
                print(
                    f"[rag] Semantic embedders unavailable ({type(exc).__name__}); "
                    "falling back to fast multilingual embedder.",
                    flush=True,
                )

    if requested == "auto":
        try:
            return (
                SentenceTransformerEmbeddingFunction(
                    model_name=model_name,
                    local_files_only=not allow_download,
                ),
                "semantic",
            )
        except Exception:
            pass
        try:
            return ChromaONNXEmbeddingFunction(local_files_only=not allow_download), "onnx"
        except Exception:
            pass

    return SprintsFastEmbeddingFunction(dim=384), "fast"


class _LocalChromaCollection:
    """Persistent cosine-similarity collection mirroring ChromaDB's exact API."""

    def __init__(self, persist_file: Path, embedder: Any) -> None:
        self._file = persist_file
        self._embedder = embedder
        self._records: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self._file.exists():
            self._records = json.loads(self._file.read_text(encoding="utf-8"))

    def _save(self) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        self._file.write_text(json.dumps(self._records), encoding="utf-8")

    def count(self) -> int:
        return len(self._records)

    def upsert(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        vectors = self._embedder(documents)
        for doc_id, doc, meta, vec in zip(ids, documents, metadatas, vectors):
            self._records[doc_id] = {
                "document": doc,
                "metadata": meta,
                "embedding": vec,
            }
        self._save()

    def query(self, query_texts: list[str], n_results: int = 4) -> dict[str, Any]:
        q_vec = self._embedder(query_texts)[0]
        scored: list[tuple[float, dict[str, Any]]] = []
        for rec in self._records.values():
            dot = sum(a * b for a, b in zip(q_vec, rec["embedding"]))
            dist = max(0.0, 1.0 - dot)
            scored.append((dist, rec))
        scored.sort(key=lambda item: item[0])
        top = scored[:n_results]
        return {
            "documents": [[r["document"] for _, r in top]],
            "metadatas": [[r["metadata"] for _, r in top]],
            "distances": [[d for d, _ in top]],
        }


class _LocalChromaClient:
    """ChromaDB-compatible persistent client used when OS policy blocks native DLLs."""

    def __init__(self, path: str) -> None:
        self._dir = Path(path)
        self._dir.mkdir(parents=True, exist_ok=True)

    def get_or_create_collection(
        self,
        name: str,
        embedding_function: Any,
        metadata: dict[str, Any] | None = None,
    ) -> _LocalChromaCollection:
        return _LocalChromaCollection(self._dir / f"{name}.json", embedding_function)

    def delete_collection(self, name: str) -> None:
        target = self._dir / f"{name}.json"
        if target.exists():
            target.unlink()


@dataclass
class RetrievedChunk:
    """Single retrieved curriculum chunk with metadata and similarity score."""

    content: str
    source: str
    sprint: str
    module: str
    similarity: float


class SprintsCurriculumVectorStore:
    """ChromaDB-backed vector store for Sprints bootcamp curriculum ingestion and RAG."""

    def __init__(self, config: OrchestratorConfig = DEFAULT_CONFIG, embedder: Any | None = None) -> None:
        self.config = config
        self.config.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        if embedder is not None:
            self._embedder = embedder
            suffix = getattr(embedder, "backend_id", "custom").split("-")[0]
        else:
            self._embedder, suffix = resolve_embedding_function(config)

        self.embedding_backend: str = getattr(self._embedder, "backend_id", "custom")
        self.embedding_model: str = getattr(self._embedder, "model_id", type(self._embedder).__name__)
        self.collection_name = (
            config.chroma_collection_name
            if suffix == "fast"
            else f"{config.chroma_collection_name}_{suffix}"
        )
        self.backend_name = "chromadb" if _CHROMADB_AVAILABLE else "chromadb-local-fallback"

        if _CHROMADB_AVAILABLE and chromadb is not None:
            from chromadb.config import Settings as ChromaSettings

            self._client: Any = chromadb.PersistentClient(
                path=str(self.config.chroma_persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        else:
            self._client = _LocalChromaClient(path=str(self.config.chroma_persist_dir))

        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> Any:
        """Fetch or recreate the active ChromaDB collection (self-heals after external reset)."""
        return self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedder,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _chunk_markdown(
        text: str, source_name: str, chunk_size: int, chunk_overlap: int
    ) -> list[dict[str, Any]]:
        """Split a curriculum markdown document into overlapping section-aware chunks."""
        sprint_label = (
            "Sprint 1"
            if "sprint1" in source_name.lower()
            else "Sprint 2"
            if "sprint2" in source_name.lower()
            else "Career Placement"
            if "career" in source_name.lower()
            else "Uploaded Curriculum"
        )
        sections = re.split(r"(?m)^(?=## )", text.strip())
        chunks: list[dict[str, Any]] = []
        chunk_idx = 0

        for section in sections:
            section = section.strip()
            if not section:
                continue
            first_line = section.splitlines()[0].lstrip("# ").strip()
            module_label = first_line[:90]

            if len(section) <= chunk_size:
                chunks.append(
                    {
                        "id": f"{source_name}::chunk_{chunk_idx}",
                        "text": section,
                        "metadata": {
                            "source": source_name,
                            "sprint": sprint_label,
                            "module": module_label,
                        },
                    }
                )
                chunk_idx += 1
            else:
                start = 0
                while start < len(section):
                    end = min(len(section), start + chunk_size)
                    piece = section[start:end].strip()
                    if piece:
                        chunks.append(
                            {
                                "id": f"{source_name}::chunk_{chunk_idx}",
                                "text": piece,
                                "metadata": {
                                    "source": source_name,
                                    "sprint": sprint_label,
                                    "module": module_label,
                                },
                            }
                        )
                        chunk_idx += 1
                    if end == len(section):
                        break
                    next_start = max(0, end - chunk_overlap)
                    ws = section.find(" ", next_start)
                    start = ws + 1 if ws != -1 and ws < end else next_start
        return chunks

    def ingest_curriculum(self, curriculum_dir: Path | None = None, reset: bool = False) -> int:
        """Load, chunk, embed, and persist all curriculum markdown/text files."""
        target_dir = curriculum_dir or self.config.curriculum_dir
        if reset:
            try:
                self._client.delete_collection(self.collection_name)
            except Exception:
                pass
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self._embedder,
                metadata={"hnsw:space": "cosine"},
            )

        all_chunks: list[dict[str, Any]] = []
        files = sorted(list(target_dir.glob("*.md")) + list(target_dir.glob("*.txt")))
        for doc_file in files:
            content = doc_file.read_text(encoding="utf-8")
            all_chunks.extend(
                self._chunk_markdown(
                    content,
                    source_name=doc_file.name,
                    chunk_size=self.config.chunk_size,
                    chunk_overlap=self.config.chunk_overlap,
                )
            )

        if all_chunks:
            self._collection.upsert(
                ids=[c["id"] for c in all_chunks],
                documents=[c["text"] for c in all_chunks],
                metadatas=[c["metadata"] for c in all_chunks],
            )
        return len(all_chunks)

    def ingest_document_text(self, filename: str, content: str) -> int:
        """Save a new curriculum document to disk and immediately upsert its chunks."""
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(filename).name)
        if not safe_name.endswith((".md", ".txt")):
            safe_name = f"{safe_name}.md"
        self.config.curriculum_dir.mkdir(parents=True, exist_ok=True)
        target_file = self.config.curriculum_dir / safe_name
        target_file.write_text(content, encoding="utf-8")

        chunks = self._chunk_markdown(
            content,
            source_name=safe_name,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        if chunks:
            self._collection = self._get_or_create_collection()
            self._collection.upsert(
                ids=[c["id"] for c in chunks],
                documents=[c["text"] for c in chunks],
                metadatas=[c["metadata"] for c in chunks],
            )
        return len(chunks)

    def ensure_indexed(self) -> int:
        """Ensure the vector collection is populated before retrieval."""
        try:
            count = self._collection.count()
        except Exception:
            self._collection = self._get_or_create_collection()
            count = self._collection.count()
        if count == 0:
            return self.ingest_curriculum()
        return count

    def retrieve(self, query: str, top_k: int | None = None) -> tuple[list[RetrievedChunk], float]:
        """Query the vector store and return top-k chunks alongside exact latency in ms."""
        self.ensure_indexed()
        k = top_k or self.config.rag_top_k

        t0 = time.perf_counter()
        try:
            res = self._collection.query(query_texts=[query], n_results=k)
        except Exception:
            self._collection = self._get_or_create_collection()
            res = self._collection.query(query_texts=[query], n_results=k)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        chunks: list[RetrievedChunk] = []
        for doc, meta, dist in zip(docs, metas, dists):
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            chunks.append(
                RetrievedChunk(
                    content=doc,
                    source=str(meta.get("source", "unknown")),
                    sprint=str(meta.get("sprint", "Unknown")),
                    module=str(meta.get("module", "General")),
                    similarity=round(similarity, 4),
                )
            )
        return chunks, round(latency_ms, 2)
