"""Optional local Ollama LLM context polisher (strict punctuation & homophone cleanup)."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

OLLAMA_URL = "http://127.0.0.1:11434"
_PREFERRED_PREFIXES = ("qwen2.5", "qwen3", "llama3.2", "llama3.1", "llama3", "mistral", "gemma")


def detect_ollama_model(timeout_sec: float = 0.35) -> dict[str, Any]:
    """Check if local Ollama is running and select the best local chat model (no cloud tags)."""
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [
            m.get("name", "")
            for m in data.get("models", [])
            if m.get("name")
            and "embed" not in m["name"].lower()
            and "cloud" not in m["name"].lower()
        ]
        if not models:
            return {"available": False, "model": None, "models": []}
        chosen = models[0]
        for pref in _PREFERRED_PREFIXES:
            match = next((m for m in models if m.lower().startswith(pref)), None)
            if match:
                chosen = match
                break
        return {"available": True, "model": chosen, "models": models}
    except Exception:
        return {"available": False, "model": None, "models": []}


def polish_english_transcript(
    text: str,
    model_name: str | None = None,
    timeout_sec: float = 3.0,
) -> str | None:
    """Strictly fix punctuation, capitalization, and obvious homophones without altering words.

    Returns the polished string, or None if Ollama is unavailable or output violates word-preservation.
    """
    cleaned = text.strip()
    if not cleaned or len(cleaned.split()) < 3:
        return None

    if not model_name:
        info = detect_ollama_model(timeout_sec=0.3)
        if not info["available"] or not info["model"]:
            return None
        model_name = info["model"]

    prompt = (
        "Fix ONLY punctuation, capitalization, and obvious speech-to-text homophone/spelling typos "
        "in the following English transcript. Do NOT add, delete, summarize, or rephrase any words. "
        "Output ONLY the corrected transcript and nothing else.\n\n"
        f"Transcript: {cleaned}"
    )
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_predict": max(64, len(cleaned) // 2 + 32)},
        }
    ).encode("utf-8")

    try:
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        candidate = str(out.get("response", "")).strip().strip('"').strip()
        if not candidate:
            return None
        # Guardrail: reject commentary or major word-count drift
        orig_n = len(cleaned.split())
        cand_n = len(candidate.split())
        if abs(cand_n - orig_n) > max(2, int(0.2 * orig_n)):
            return None
        if candidate.lower().startswith(("here is", "corrected", "sure", "transcript:")):
            return None
        return candidate
    except Exception:
        return None
