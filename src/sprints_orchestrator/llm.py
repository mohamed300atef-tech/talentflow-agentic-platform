"""Groq Live LLM Client with Automatic Model Discovery & Offline Resilience.

Maps to Sprints Curriculum:
- Sprint 1, Module 2: Powers strongly typed prompt execution using Groq Chat Completions
  when `GROQ_API_KEY` is configured, automatically discovering an active chat model if a
  pinned model ID is rotated, and falling back cleanly to deterministic local synthesis
  when offline or rate-limited.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

_NON_CHAT_TOKENS = ("whisper", "tts", "playai", "guard", "safeguard", "embed", "rerank", "orpheus")
_DISCOVERED_MODELS_CACHE: list[str] | None = None


def is_groq_enabled() -> bool:
    """Return True if a non-empty GROQ_API_KEY is available in the environment."""
    return bool(os.getenv("GROQ_API_KEY", "").strip())


def _discover_groq_chat_models(api_key: str, timeout: float = 6.0) -> list[str]:
    """Query Groq /models once to discover active chat-capable models for this key."""
    global _DISCOVERED_MODELS_CACHE
    if _DISCOVERED_MODELS_CACHE is not None:
        return _DISCOVERED_MODELS_CACHE
    try:
        resp = httpx.get(
            GROQ_MODELS_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "User-Agent": "TalentFlowAI/2.0",
            },
            timeout=timeout,
        )
        if resp.status_code != 200:
            _DISCOVERED_MODELS_CACHE = []
            return []
        data = resp.json().get("data") or []
        candidates: list[str] = []
        for item in data:
            mid = str(item.get("id", "")).strip()
            low = mid.lower()
            if not mid or any(tok in low for tok in _NON_CHAT_TOKENS):
                continue
            candidates.append(mid)
        # Prefer larger flagship chat models first
        def _rank(mid: str) -> tuple[int, str]:
            low = mid.lower()
            if "gpt-oss-120b" in low:
                return (0, mid)
            if "llama-4" in low or "70b" in low or "qwen" in low:
                return (1, mid)
            if "gpt-oss-20b" in low or "llama" in low:
                return (2, mid)
            return (3, mid)

        candidates.sort(key=_rank)
        _DISCOVERED_MODELS_CACHE = candidates[:5]
        return _DISCOVERED_MODELS_CACHE
    except Exception:
        _DISCOVERED_MODELS_CACHE = []
        return []


def call_groq_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout: float = 15.0,
) -> str | None:
    """Invoke Groq Chat Completions API and return assistant text, or None on failure.

    Never raises network exceptions so the LangGraph orchestrator degrades gracefully
    when running in offline/sandboxed test environments.
    """
    api_key = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
    if not api_key:
        return None

    primary_model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    models_to_try: list[str] = []
    for candidate in (primary_model, "openai/gpt-oss-120b", "openai/gpt-oss-20b"):
        if candidate and candidate not in models_to_try:
            models_to_try.append(candidate)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "TalentFlowAI/2.0",
    }

    def _try_model(model: str) -> tuple[str | None, int | None]:
        try:
            resp = httpx.post(
                GROQ_API_URL,
                headers=headers,
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=timeout,
            )
            if resp.status_code != 200:
                print(
                    f"[llm] Groq non-200 response: status={resp.status_code} model={model} "
                    f"body={resp.text[:160]}",
                    flush=True,
                )
                return None, resp.status_code
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return None, 200
            content = choices[0].get("message", {}).get("content", "").strip()
            return (content or None), 200
        except Exception as exc:
            print(f"[llm] Groq request exception on model={model}: {type(exc).__name__}", flush=True)
            return None, None

    saw_not_found = False
    for model in models_to_try:
        content, status = _try_model(model)
        if content:
            return content
        if status == 404:
            saw_not_found = True

    if saw_not_found:
        for model in _discover_groq_chat_models(api_key):
            if model in models_to_try:
                continue
            content, _ = _try_model(model)
            if content:
                return content

    return None
