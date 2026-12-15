"""Unified AI text generation supporting local Ollama ($0) and Gemini Flash."""

import json
import logging
import urllib.request

from src.config import Settings

logger = logging.getLogger(__name__)


def generate_ai_text(prompt: str, settings: Settings | None, timeout_sec: float = 20.0) -> str | None:
    """Generate text using local Ollama if configured, otherwise Gemini Flash."""
    if not settings:
        return None

    ollama_model = (getattr(settings, "ollama_model", "") or "").strip()
    ollama_url = (getattr(settings, "ollama_url", "") or "http://127.0.0.1:11434").rstrip("/")
    if ollama_model:
        try:
            payload = json.dumps({"model": ollama_model, "prompt": prompt, "stream": False}).encode("utf-8")
            req = urllib.request.Request(
                f"{ollama_url}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = str(data.get("response") or "").strip()
            if text:
                return text
        except Exception as exc:
            logger.warning("Ollama generation failed (%s); checking Gemini fallback", exc)

    if settings.gemini_api_key:
        try:
            from google import genai

            client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options={"timeout": int(timeout_sec * 1000)},
            )
            resp = client.models.generate_content(model="gemini-3.8-flash", contents=prompt)
            text = (resp.text or "").strip()
            if text:
                return text
        except Exception as exc:
            logger.warning("Gemini generation failed (%s)", exc)

    return None
