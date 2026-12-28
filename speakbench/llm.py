"""Client for llama-server's OpenAI-compatible chat API."""

from __future__ import annotations

import json
from collections.abc import Iterator

import httpx


class LLMClient:
    def __init__(self, base_url: str, model: str, temperature: float = 0.7, max_tokens: int = 256):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._http = httpx.Client(timeout=httpx.Timeout(120.0, connect=5.0))

    def _body(self, messages: list[dict], **extra) -> dict:
        return {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            # Gemma 4 can think before answering; a spoken reply cannot wait for that.
            "chat_template_kwargs": {"enable_thinking": False},
            **extra,
        }

    def check(self) -> str | None:
        """None if the server is ready, else what is wrong."""
        try:
            r = self._http.get(f"{self.base_url}/health", timeout=3)
        except httpx.HTTPError as e:
            return f"cannot reach {self.base_url} ({type(e).__name__})"
        if r.status_code != 200:
            return f"{self.base_url}/health answered {r.status_code}: {r.text[:200]}"
        return None

    def stream(self, messages: list[dict]) -> Iterator[str]:
        """Yield the reply's text as it is generated."""
        body = self._body(messages, stream=True)
        with self._http.stream("POST", f"{self.base_url}/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                r.read()
                raise RuntimeError(f"LLM error {r.status_code}: {r.text[:300]}")
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                choices = json.loads(data).get("choices") or []
                if choices and (piece := choices[0].get("delta", {}).get("content")):
                    yield piece

    def json(self, messages: list[dict], schema: dict, temperature: float = 0.2) -> dict:
        """One reply constrained to a JSON schema (llama-server turns it into a grammar)."""
        body = self._body(
            messages,
            temperature=temperature,
            response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
        )
        r = self._http.post(f"{self.base_url}/v1/chat/completions", json=body)
        if r.status_code != 200:
            raise RuntimeError(f"LLM error {r.status_code}: {r.text[:300]}")
        return json.loads(r.json()["choices"][0]["message"]["content"])
