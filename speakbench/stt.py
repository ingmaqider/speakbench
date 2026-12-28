"""Client for an OpenAI-compatible transcription server.

`nemo-speech serve` (NeMo-Speech.cpp, which reads the local Parakeet GGUF) and
`speech serve` (speech.cpp) both answer POST /v1/audio/transcriptions.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass, field

import httpx
import numpy as np


@dataclass
class Word:
    text: str
    start: float
    end: float
    confidence: float | None


@dataclass
class Transcript:
    text: str
    language: str | None = None
    words: list[Word] = field(default_factory=list)


def wav_bytes(pcm: np.ndarray, sample_rate: int) -> bytes:
    """Mono float32 samples in [-1, 1] as a 16-bit PCM WAV file."""
    pcm16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


class STTClient:
    def __init__(self, base_url: str, model: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._http = httpx.Client(timeout=httpx.Timeout(60.0, connect=5.0))

    def check(self) -> str | None:
        """None if the server is ready, else what is wrong."""
        try:
            r = self._http.get(f"{self.base_url}/health", timeout=3)
        except httpx.HTTPError as e:
            return f"cannot reach {self.base_url} ({type(e).__name__})"
        if r.status_code != 200:
            return f"{self.base_url}/health answered {r.status_code}: {r.text[:200]}"
        return None

    def transcribe(self, pcm: np.ndarray, sample_rate: int, language: str | None = None) -> Transcript:
        data = {"response_format": "verbose_json"}
        if language:
            data["language"] = language
        if self.model:
            data["model"] = self.model
        files = {"file": ("speech.wav", wav_bytes(pcm, sample_rate), "audio/wav")}
        r = self._http.post(f"{self.base_url}/v1/audio/transcriptions", data=data, files=files)
        if r.status_code != 200:
            raise RuntimeError(f"STT error {r.status_code}: {r.text[:300]}")
        body = r.json()
        words = [
            Word(
                text=str(w.get("word", "")).strip(),
                start=float(w.get("start", 0.0)),
                end=float(w.get("end", 0.0)),
                confidence=w.get("confidence"),
            )
            for w in body.get("words") or []
        ]
        return Transcript(text=str(body.get("text", "")).strip(), language=body.get("language"), words=words)
