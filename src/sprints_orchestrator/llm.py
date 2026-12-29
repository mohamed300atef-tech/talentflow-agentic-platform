"""Groq Live LLM Client with Automatic Offline/Fallback Resilience.

Maps to Sprints Curriculum:
- Sprint 1, Module 2: Powers strongly typed prompt execution using Groq's
  `llama-3.3-70b-versatile` model when `GROQ_API_KEY` is configured in `.env`,
  falling back cleanly to deterministic local synthesis if offline or rate-limited.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


def is_groq_enabled() -> bool:
    """Return True if a non-empty GROQ_API_KEY is available in the environment."""
    return bool(os.getenv("GROQ_API_KEY", "").strip())


def call_groq_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 420,
    timeout: float = 12.0,
) -> str | None:
    """Invoke Groq Chat Completions API and return assistant text, or None on failure.

    Never raises network exceptions so the LangGraph orchestrator degrades gracefully
    when running in offline/sandboxed test environments.
    """
    api_key = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
    if not api_key:
        return None

    primary_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile"
    models_to_try: list[str] = []
    for candidate in (primary_model, "llama-3.3-70b-versatile", "llama-3.1-8b-instant"):
        if candidate and candidate not in models_to_try:
            models_to_try.append(candidate)

    for model in models_to_try:
        try:
            resp = httpx.post(
                GROQ_API_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": "TalentFlowAI/2.0",
                },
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
                continue
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                continue
            content = choices[0].get("message", {}).get("content", "").strip()
            if content:
                return content
        except Exception as exc:
            print(f"[llm] Groq request exception on model={model}: {type(exc).__name__}", flush=True)
            continue
    return None
