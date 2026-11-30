"""LLM access layer. Embeddings always stay local (Ollama); the *chat* model can be local or a frontier API."""
import json
import re
from dataclasses import dataclass
from typing import Iterator

import httpx

from .config import settings

PROVIDERS = {
    "ollama": {"label": "Local (Ollama)", "base_url": settings.ollama_url, "needs_key": False},
    "openai": {"label": "OpenAI", "base_url": "https://api.openai.com/v1", "needs_key": True},
    "anthropic": {"label": "Anthropic (Claude)", "base_url": "https://api.anthropic.com/v1", "needs_key": True},
    "gemini": {"label": "Google Gemini",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "needs_key": True},
    "openai_compatible": {"label": "OpenAI-compatible (custom endpoint)", "base_url": None, "needs_key": True},
}
_NON_CHAT = re.compile(r"embed|whisper|tts|dall-e|moderation|image|audio|realtime|transcribe|davinci|babbage", re.I)


class LLMError(Exception):
    """Safe-to-show error message (never contains secrets)."""


@dataclass(frozen=True)
class Choice:
    provider: str = "ollama"
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None

    def __repr__(self) -> str:  # keep keys out of logs/tracebacks
        return f"Choice(provider={self.provider!r}, model={self.model!r})"


_local = httpx.Client(base_url=settings.ollama_url, timeout=httpx.Timeout(300.0))


def _fail(r: httpx.Response, provider: str):
    if r.status_code in (401, 403):
        raise LLMError(f"{provider}: invalid API key or no access to this model.")
    if r.status_code == 404:
        raise LLMError(f"{provider}: model or endpoint not found.")
    if r.status_code == 429:
        raise LLMError(f"{provider}: rate limit or quota exceeded.")
    try:
        msg = r.json().get("error", {})
        msg = msg.get("message") if isinstance(msg, dict) else str(msg)
    except Exception:
        msg = None
    raise LLMError(f"{provider}: request failed ({r.status_code}). {str(msg or '')[:200]}")


def _request(method: str, url: str, provider: str, **kw) -> httpx.Response:
    try:
        r = httpx.request(method, url, timeout=kw.pop("timeout", 300), **kw)
    except httpx.HTTPError as e:
        raise LLMError(f"{provider}: could not reach the service ({type(e).__name__}).") from None
    if r.status_code >= 400:
        _fail(r, provider)
    return r


def _base(c: Choice) -> str:
    return (c.base_url or PROVIDERS[c.provider]["base_url"] or "").rstrip("/")


def _headers(c: Choice) -> dict:
    if c.provider == "anthropic":
        return {"x-api-key": c.api_key or "", "anthropic-version": "2023-06-01"}
    return {"Authorization": f"Bearer {c.api_key}"}


# ---------------- model listing ----------------
def list_local_models() -> list[str]:
    try:
        r = _local.get("/api/tags", timeout=5)
        r.raise_for_status()
    except httpx.HTTPError:
        return []
    return sorted(m["name"] for m in r.json().get("models", []) if not _NON_CHAT.search(m["name"]))


def list_models(c: Choice) -> list[str]:
    """Also serves as the API-key check when a connection is created."""
    if c.provider == "ollama":
        return list_local_models()
    r = _request("GET", f"{_base(c)}/models", PROVIDERS[c.provider]["label"], headers=_headers(c), timeout=20)
    items = r.json().get("data") or r.json().get("models") or []
    ids = [str(i.get("id") or i.get("name", "")).removeprefix("models/") for i in items]
    return sorted({i for i in ids if i and not _NON_CHAT.search(i)})


# ---------------- embeddings (always local) ----------------
def embed(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), 32):
        r = _local.post("/api/embed", json={"model": settings.embed_model, "input": texts[i:i + 32]})
        r.raise_for_status()
        out.extend(r.json()["embeddings"])
    return out


# ---------------- chat ----------------
def chat(messages: list[dict], json_mode: bool = False, choice: Choice | None = None) -> str:
    c = choice or Choice()
    model = c.model or settings.llm_model
    label = PROVIDERS[c.provider]["label"]

    if c.provider == "ollama":
        body = {"model": model, "messages": messages, "stream": False, "options": {"temperature": 0.2}}
        if json_mode:
            body["format"] = "json"
        try:
            r = _local.post("/api/chat", json=body)
        except httpx.HTTPError:
            raise LLMError("Local model server (Ollama) is not reachable.") from None
        if r.status_code >= 400:
            _fail(r, label)
        return r.json()["message"]["content"]

    if c.provider == "anthropic":
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        body = {"model": model, "max_tokens": 4096, "temperature": 0.2, "messages": turns}
        if system:
            body["system"] = system
        r = _request("POST", f"{_base(c)}/messages", label, headers=_headers(c), json=body)
        return "".join(p.get("text", "") for p in r.json().get("content", []))

    body = {"model": model, "messages": messages}
    if json_mode and c.provider in ("openai", "gemini"):
        body["response_format"] = {"type": "json_object"}
    r = _request("POST", f"{_base(c)}/chat/completions", label, headers=_headers(c), json=body)
    return r.json()["choices"][0]["message"]["content"] or ""


def chat_stream(messages: list[dict], choice: Choice | None = None) -> Iterator[str]:
    c = choice or Choice()
    if c.provider != "ollama":
        yield chat(messages, choice=c)  # non-streaming fallback for hosted providers
        return
    body = {"model": c.model or settings.llm_model, "messages": messages, "stream": True,
            "options": {"temperature": 0.2}}
    with _local.stream("POST", "/api/chat", json=body) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line and (piece := json.loads(line).get("message", {}).get("content")):
                yield piece
