"""Swappable free LLM providers. Plain `requests`, no SDKs."""
from __future__ import annotations
import hashlib
import os
import time
from pathlib import Path
import requests


class LLMError(Exception):
    pass


class Provider:
    name = "base"

    def generate(self, prompt: str) -> str:
        raise NotImplementedError


def _post(url, body, headers=None, params=None, retries=5, timeout=120):
    delay = 5.0
    for attempt in range(retries):
        try:
            r = requests.post(url, json=body, headers=headers, params=params, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                try:
                    wait = float(r.headers.get("retry-after", delay))
                except ValueError:
                    wait = delay
                time.sleep(wait)
                delay *= 2
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise LLMError(str(e)) from e
            time.sleep(delay)
            delay *= 2
    raise LLMError("Rate limited or failing after retries")


class Gemini(Provider):
    name = "gemini"

    def __init__(self, model: str | None = None):
        self.key = os.environ.get("GEMINI_API_KEY")
        if not self.key:
            raise LLMError("Set GEMINI_API_KEY (free key from Google AI Studio).")
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")

    def generate(self, prompt: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
        }
        data = _post(url, body, params={"key": self.key})
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError) as e:
            raise LLMError(f"Unexpected Gemini response: {str(data)[:300]}") from e


class Groq(Provider):
    name = "groq"

    def __init__(self, model: str | None = None):
        self.key = os.environ.get("GROQ_API_KEY")
        if not self.key:
            raise LLMError("Set GROQ_API_KEY (free key from console.groq.com).")
        self.model = model or os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

    def generate(self, prompt: str) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        data = _post("https://api.groq.com/openai/v1/chat/completions", body,
                     headers={"Authorization": f"Bearer {self.key}"})
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise LLMError(f"Unexpected Groq response: {str(data)[:300]}") from e


class Ollama(Provider):
    name = "ollama"

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("OLLAMA_MODEL", "llama3.2")
        self.host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    def generate(self, prompt: str) -> str:
        body = {"model": self.model, "prompt": prompt, "stream": False, "format": "json"}
        data = _post(f"{self.host}/api/generate", body, timeout=600)
        return data.get("response", "")


class Cached(Provider):
    """Disk cache so reruns and rate-limit retries never repeat a paid/limited call."""

    def __init__(self, inner: Provider, cache_dir: str):
        self.inner = inner
        self.name = inner.name
        self.dir = Path(cache_dir) / "llm"
        self.dir.mkdir(parents=True, exist_ok=True)

    def generate(self, prompt: str) -> str:
        key = hashlib.sha1(f"{self.inner.name}|{getattr(self.inner, 'model', '')}|{prompt}".encode()).hexdigest()
        f = self.dir / f"{key}.txt"
        if f.exists():
            return f.read_text(encoding="utf-8")
        out = self.inner.generate(prompt)
        f.write_text(out, encoding="utf-8")
        return out


PROVIDERS = {"gemini": Gemini, "groq": Groq, "ollama": Ollama}


def make_provider(name: str, cache_dir: str = ".cache") -> Provider:
    if name not in PROVIDERS:
        raise LLMError(f"Unknown LLM '{name}'. Options: {', '.join(PROVIDERS)}")
    return Cached(PROVIDERS[name](), cache_dir)
