"""Offline NOC Intent Translator with Optional Multi-Provider Supervisory LLM Layer."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import httpx

from garro.config import IntentLLMConfig, SLAPreference

MAX_INTENT_CHARS = 500

_LLM_SYSTEM_PROMPT = """You translate network operator NOC intents into 5 normalized float weights in [0, 1] summing to 1.0.
Return ONLY a JSON object with keys:
{"alpha_latency": float, "alpha_loss": float, "alpha_mlu": float, "alpha_cost": float, "alpha_flap": float}
No markdown fences, no commentary."""


def _clip_unit(value: object) -> float:
    """Coerce an untrusted LLM-provided weight into a finite float within [0, 1]."""
    num = float(value)  # type: ignore[arg-type]
    if num != num:  # NaN guard
        return 0.0
    return max(0.0, min(1.0, num))


@dataclass(frozen=True)
class IntentTranslationResult:
    """Immutable result of translating an operator natural-language or preset intent."""

    intent_text: str
    preference: SLAPreference
    source: str  # "preset" | "offline_semantic" | "llm:<provider>" | "fallback_offline"


def translate_intent_offline(text: str) -> IntentTranslationResult:
    """Deterministic air-gapped NOC semantic & preset parser (zero external API calls)."""
    cleaned = text.strip()[:MAX_INTENT_CHARS]
    if not cleaned:
        return IntentTranslationResult("", SLAPreference.from_preset("balanced"), "preset")

    lower = cleaned.lower()
    for preset in (
        "balanced",
        "low_latency",
        "subsea_emergency",
        "ixpn_cost_saver",
        "bulk_dc_sync",
    ):
        if lower == preset:
            return IntentTranslationResult(cleaned, SLAPreference.from_preset(preset), "preset")

    # Weighted keyword scoring across the 5 NOC axes
    scores = {
        "lat": 0.22,
        "loss": 0.20,
        "mlu": 0.22,
        "cost": 0.12,
        "flap": 0.12,
    }

    if any(k in lower for k in ("latency", "rtt", "voip", "video", "fintech", "trading", "fast", "real-time")):
        scores["lat"] += 0.48
    if any(k in lower for k in ("loss", "drop", "subsea", "cut", "emergency", "brownout", "reliable", "zero")):
        scores["loss"] += 0.45
    if any(k in lower for k in ("throughput", "mlu", "balance", "bulk", "backup", "allreduce", "elephant", "congestion")):
        scores["mlu"] += 0.42
    if any(k in lower for k in ("cost", "ixpn", "peering", "local", "transit", "cheap", "budget", "save")):
        scores["cost"] += 0.46
    if any(k in lower for k in ("flap", "stable", "oscillat", "damp", "hold", "steady")):
        scores["flap"] += 0.40

    pref = SLAPreference(
        alpha_latency=min(scores["lat"], 1.0),
        alpha_loss=min(scores["loss"], 1.0),
        alpha_mlu=min(scores["mlu"], 1.0),
        alpha_cost=min(scores["cost"], 1.0),
        alpha_flap=min(scores["flap"], 1.0),
    ).normalized()
    return IntentTranslationResult(cleaned, pref, "offline_semantic")


class SupervisoryIntentTranslator:
    """Translates NOC intents offline by default, with optional Groq/Gemini/OpenAI/Ollama LLM."""

    def __init__(self, cfg: IntentLLMConfig | None = None) -> None:
        self.cfg = cfg or IntentLLMConfig()

    async def translate(self, text: str) -> IntentTranslationResult:
        cleaned = text.strip()[:MAX_INTENT_CHARS]
        offline_res = translate_intent_offline(cleaned)
        if (
            not self.cfg.enabled
            or self.cfg.provider == "offline"
            or offline_res.source == "preset"
        ):
            return offline_res

        try:
            raw_json = await self._query_provider(cleaned)
            match = re.search(r"\{.*\}", raw_json, flags=re.DOTALL)
            parsed = json.loads(match.group(0) if match else raw_json)
            pref = SLAPreference(
                alpha_latency=_clip_unit(parsed["alpha_latency"]),
                alpha_loss=_clip_unit(parsed["alpha_loss"]),
                alpha_mlu=_clip_unit(parsed["alpha_mlu"]),
                alpha_cost=_clip_unit(parsed["alpha_cost"]),
                alpha_flap=_clip_unit(parsed["alpha_flap"]),
            ).normalized()
            return IntentTranslationResult(cleaned, pref, f"llm:{self.cfg.provider}")
        except Exception:
            return IntentTranslationResult(
                cleaned, offline_res.preference, "fallback_offline"
            )

    async def _query_provider(self, prompt: str) -> str:
        timeout = httpx.Timeout(self.cfg.timeout_seconds)
        async with httpx.AsyncClient(timeout=timeout) as client:
            if self.cfg.provider in ("groq", "openai"):
                env_name = "GROQ_API_KEY" if self.cfg.provider == "groq" else "OPENAI_API_KEY"
                api_key = os.environ.get(env_name, "").strip()
                if not api_key:
                    raise RuntimeError(f"{env_name} not configured")
                url = (
                    "https://api.groq.com/openai/v1/chat/completions"
                    if self.cfg.provider == "groq"
                    else "https://api.openai.com/v1/chat/completions"
                )
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": self.cfg.model,
                        "temperature": self.cfg.temperature,
                        "messages": [
                            {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                    },
                )
                resp.raise_for_status()
                return str(resp.json()["choices"][0]["message"]["content"])

            if self.cfg.provider == "gemini":
                api_key = os.environ.get("GEMINI_API_KEY", "").strip()
                if not api_key:
                    raise RuntimeError("GEMINI_API_KEY not configured")
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.cfg.model}:generateContent"
                resp = await client.post(
                    url,
                    headers={"x-goog-api-key": api_key},
                    json={
                        "contents": [
                            {"parts": [{"text": f"{_LLM_SYSTEM_PROMPT}\n\nIntent: {prompt}"}]}
                        ]
                    },
                )
                resp.raise_for_status()
                return str(
                    resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                )

            if self.cfg.provider == "ollama":
                url = f"{self.cfg.ollama_base_url.rstrip('/')}/api/generate"
                resp = await client.post(
                    url,
                    json={
                        "model": self.cfg.model,
                        "prompt": f"{_LLM_SYSTEM_PROMPT}\n\nIntent: {prompt}",
                        "stream": False,
                    },
                )
                resp.raise_for_status()
                return str(resp.json()["response"])

        raise ValueError(f"Unsupported provider: {self.cfg.provider}")
