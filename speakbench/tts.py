"""Phonon text-to-speech through the `ptts` runtime, in process, on the CPU or a GPU."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import ptts

TTS_DEVICES = ("auto", "cpu", "cuda")


def available_devices() -> list[str]:
    """The devices this `ptts` build can run on ("cuda" only in a build with the cuda feature)."""
    return list(ptts.available_devices())


class Speaker:
    def __init__(self, checkpoint: Path, lang: str, voice: str, slowness: float = 0.0,
                 threads: int = 4, device: str = "auto"):
        """`device`: "cpu", "cuda", or "auto" for CUDA when this build has it and it starts, else the CPU."""
        if device not in TTS_DEVICES:
            raise ValueError(f"device must be one of {TTS_DEVICES}, not {device!r}")
        if device != "auto" and device not in available_devices():
            raise RuntimeError(
                f"this ptts build cannot run on {device!r} (it has: {', '.join(available_devices())}); "
                "see the README for building ptts with CUDA"
            )
        # ptts uses one thread per core by default, which is slower for a single stream.
        ptts.set_num_threads(threads)
        conditions = {"duration_delta": slowness} if slowness else None
        self.tts = self._load(checkpoint, lang, conditions, device)
        self.voice = voice
        self.sample_rate: int = self.tts.sample_rate

    @staticmethod
    def _load(checkpoint: Path, lang: str, conditions: dict | None, device: str) -> ptts.TTS:
        # With q8 weights, ptts's own "auto" picks the CPU: a GPU has to be asked for by name.
        if device == "auto":
            if "cuda" in available_devices():
                try:
                    return ptts.TTS(str(checkpoint), lang=lang, quant="q8", device="cuda", conditions=conditions)
                except Exception as e:
                    print(f"Phonon could not start on CUDA, using the CPU: {e}", file=sys.stderr)
            device = "cpu"
        return ptts.TTS(str(checkpoint), lang=lang, quant="q8", device=device, conditions=conditions)

    @property
    def device(self) -> str:
        """Where the model actually runs, e.g. "cpu" or "CUDA Device 0"."""
        return str(self.tts.device)

    def warm_up(self) -> None:
        """Fetch the voice from the catalog (first use only) and run the model once."""
        self.tts.synth("Hi.", voice=self.voice)

    def set_slowness(self, slowness: float) -> None:
        """0 is the normal pace; positive values speak slower, negative faster."""
        self.tts.set_conditions({"duration_delta": slowness})

    def stream(self, text: str) -> Iterator[np.ndarray]:
        stream = self.tts.stream(text, voice=self.voice)
        try:
            yield from stream
        finally:
            stream.close()
