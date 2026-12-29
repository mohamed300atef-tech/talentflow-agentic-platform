"""Groq Live LLM Client with Automatic Model Discovery, Structured JSON & Token Telemetry.

Maps to Sprints Curriculum:
- Sprint 1, Module 2: Powers strongly typed prompt execution using Groq Chat Completions
  when `GROQ_API_KEY` is configured, automatically discovering an active chat model if a
  pinned model ID is rotated, tracking exact prompt/completion token counts and USD cost,
  and falling back cleanly to deterministic local synthesis when offline or rate-limited.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

_NON_CHAT_TOKENS = ("whisper", "tts", "playai", "guard", "safeguard", "embed", "rerank", "orpheus")
_DISCOVERED_MODELS_CACHE: list[str] | None = None

# Approximate per-1M-token USD pricing for Groq-hosted models (input_usd, output_usd)
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "qwen/qwen3-32b": (0.29, 0.59),
}


def empty_token_usage(model: str | None = None) -> dict[str, Any]:
    """Return a zeroed token/cost telemetry dictionary."""
    return {
        "model": model or "deterministic-local",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "estimated_cost_usd": 0.0,
        "llm_calls": 0,
        "llm_latency_ms": 0.0,
    }


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for a Groq completion based on published per-1M-token rates."""
    low = model.lower()
    in_rate, out_rate = (0.15, 0.60)
    for key, rates in _MODEL_PRICING_PER_1M.items():
        if key in low:
            in_rate, out_rate = rates
            break
    cost = (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate
    return round(cost, 8)


def merge_token_usage(base: dict[str, Any] | None, addition: dict[str, Any] | None) -> dict[str, Any]:
    """Accumulate token and cost telemetry across multiple agent/judge LLM calls."""
    a = base or empty_token_usage()
    b = addition or empty_token_usage()
    model = b.get("model") if b.get("llm_calls", 0) > 0 else a.get("model", "deterministic-local")
    return {
        "model": model or "deterministic-local",
        "prompt_tokens": int(a.get("prompt_tokens", 0)) + int(b.get("prompt_tokens", 0)),
        "completion_tokens": int(a.get("completion_tokens", 0)) + int(b.get("completion_tokens", 0)),
        "total_tokens": int(a.get("total_tokens", 0)) + int(b.get("total_tokens", 0)),
        "estimated_cost_usd": round(
            float(a.get("estimated_cost_usd", 0.0)) + float(b.get("estimated_cost_usd", 0.0)), 8
        ),
        "llm_calls": int(a.get("llm_calls", 0)) + int(b.get("llm_calls", 0)),
        "llm_latency_ms": round(
            float(a.get("llm_latency_ms", 0.0)) + float(b.get("llm_latency_ms", 0.0)), 2
        ),
    }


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
                "User-Agent": "TalentFlowAI/3.0",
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


def call_groq_llm_with_usage(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout: float = 15.0,
    json_mode: bool = False,
) -> tuple[str | None, dict[str, Any]]:
    """Invoke Groq Chat Completions API and return `(assistant_text, token_usage)`."""
    api_key = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
    if not api_key:
        return None, empty_token_usage()

    primary_model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    models_to_try: list[str] = []
    for candidate in (primary_model, "openai/gpt-oss-120b", "openai/gpt-oss-20b"):
        if candidate and candidate not in models_to_try:
            models_to_try.append(candidate)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "TalentFlowAI/3.0",
    }

    def _try_model(model: str) -> tuple[str | None, int | None, dict[str, Any]]:
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            resp = httpx.post(GROQ_API_URL, headers=headers, json=payload, timeout=timeout)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code != 200:
                print(
                    f"[llm] Groq non-200 response: status={resp.status_code} model={model} "
                    f"body={resp.text[:160]}",
                    flush=True,
                )
                return None, resp.status_code, empty_token_usage()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return None, 200, empty_token_usage()
            content = choices[0].get("message", {}).get("content", "").strip()
            raw_usage = data.get("usage") or {}
            p_tok = int(raw_usage.get("prompt_tokens", 0))
            c_tok = int(raw_usage.get("completion_tokens", 0))
            t_tok = int(raw_usage.get("total_tokens", p_tok + c_tok))
            usage = {
                "model": data.get("model") or model,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": t_tok,
                "estimated_cost_usd": estimate_cost_usd(str(data.get("model") or model), p_tok, c_tok),
                "llm_calls": 1,
                "llm_latency_ms": elapsed_ms,
            }
            return (content or None), 200, usage
        except Exception as exc:
            print(f"[llm] Groq request exception on model={model}: {type(exc).__name__}", flush=True)
            return None, None, empty_token_usage()

    saw_not_found = False
    for model in models_to_try:
        content, status, usage = _try_model(model)
        if content:
            return content, usage
        if status == 404:
            saw_not_found = True

    if saw_not_found:
        for model in _discover_groq_chat_models(api_key):
            if model in models_to_try:
                continue
            content, _, usage = _try_model(model)
            if content:
                return content, usage

    return None, empty_token_usage()


def call_groq_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout: float = 15.0,
) -> str | None:
    """Invoke Groq Chat Completions API and return assistant text, or None on failure."""
    content, _ = call_groq_llm_with_usage(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )
    return content


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract a JSON object from an LLM response (handling optional ```json fences)."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None


def call_groq_json(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout: float = 10.0,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Invoke Groq expecting a structured JSON object, returning `(parsed_dict, token_usage)`."""
    text, usage = call_groq_llm_with_usage(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        json_mode=True,
    )
    if not text:
        return None, usage
    return _extract_json_object(text), usage
