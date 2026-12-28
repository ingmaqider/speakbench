"""Microphone capture, and speaking sentences while later ones are still being written."""

from __future__ import annotations

import queue
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

from .tts import Speaker


def resample(pcm: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or pcm.size == 0:
        return pcm.astype(np.float32, copy=False)
    if src % dst == 0:  # e.g. 48 kHz -> 16 kHz: average each group, a crude low-pass
        k = src // dst
        n = pcm.size // k * k
        return pcm[:n].reshape(-1, k).mean(axis=1).astype(np.float32)
    t = np.arange(int(pcm.size * dst / src)) * (src / dst)
    return np.interp(t, np.arange(pcm.size), pcm).astype(np.float32)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """A 16-bit PCM WAV file as mono float32 samples, and its rate."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM WAV files are supported")
        rate, channels = w.getframerate(), w.getnchannels()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm, rate


def write_wav(path: Path, pcm: np.ndarray, rate: int) -> None:
    pcm16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm16.tobytes())


class Recorder:
    """Push-to-talk capture: records from the microphone until Enter is pressed."""

    def __init__(self, target_rate: int, device: int | str | None = None):
        self.device = device
        self.target_rate = target_rate
        try:
            sd.check_input_settings(device=device, channels=1, samplerate=target_rate)
            self.rate = target_rate
        except Exception:
            self.rate = int(sd.query_devices(device, "input")["default_samplerate"])

    def record_until_enter(self) -> np.ndarray:
        chunks: list[np.ndarray] = []
        level = [0.0]

        def callback(indata, frames, time_info, status):
            chunks.append(indata[:, 0].copy())
            level[0] = float(np.sqrt(np.mean(indata[:, 0] ** 2)))

        stop = threading.Event()
        started = time.monotonic()

        def meter():
            while not stop.wait(0.1):
                bars = min(20, int(level[0] * 200))
                sys.stderr.write(f"\r  \033[31m●\033[0m recording {time.monotonic() - started:4.1f}s  "
                                 f"{'▮' * bars:<20}  (Enter to stop)")
                sys.stderr.flush()

        with sd.InputStream(samplerate=self.rate, channels=1, dtype="float32",
                            device=self.device, callback=callback):
            t = threading.Thread(target=meter, daemon=True)
            t.start()
            try:
                sys.stdin.readline()
            finally:
                stop.set()
                t.join()
        sys.stderr.write("\r\033[2K")
        pcm = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
        return resample(pcm, self.rate, self.target_rate)


class SpeechOutput:
    """Speaks sentences in order as they arrive.

    One thread synthesizes, another plays (or collects, when writing to a file), so
    the next sentence is synthesized while the current one is still playing.
    """

    _END = object()

    def __init__(self, speaker: Speaker, device: int | str | None = None, to_file: bool = False):
        self.speaker = speaker
        self.device = device
        self.to_file = to_file
        self._sentences: queue.Queue = queue.Queue()
        self._audio: queue.Queue = queue.Queue()
        self._abort = threading.Event()
        self._done = threading.Event()
        self.collected: list[np.ndarray] = []
        self.first_audio_at: float | None = None
        self.audio_seconds = 0.0
        self.error: BaseException | None = None
        threading.Thread(target=self._synthesize, daemon=True).start()
        threading.Thread(target=self._play, daemon=True).start()

    def say(self, sentence: str) -> None:
        self._sentences.put(sentence)

    def finish(self) -> None:
        """No more sentences: wait until everything has been spoken."""
        self._sentences.put(self._END)
        while not self._done.wait(0.1):  # wake up regularly so Ctrl-C gets through
            pass

    def abort(self) -> None:
        self._abort.set()
        self._sentences.put(self._END)
        self._done.wait(2)

    def _synthesize(self) -> None:
        try:
            while (sentence := self._sentences.get()) is not self._END:
                for chunk in self.speaker.stream(sentence):
                    if self._abort.is_set():
                        break
                    self._audio.put(chunk)
                if self._abort.is_set():
                    break
        except BaseException as e:  # reported by the caller after finish()
            self.error = e
        finally:
            self._audio.put(self._END)

    def _play(self) -> None:
        rate = self.speaker.sample_rate
        stream = None
        try:
            if not self.to_file:
                stream = sd.OutputStream(samplerate=rate, channels=1, dtype="float32", device=self.device)
                stream.start()
            while (chunk := self._audio.get()) is not self._END:
                if self._abort.is_set():
                    continue  # drain until the synthesizer stops
                if self.first_audio_at is None:
                    self.first_audio_at = time.monotonic()
                self.audio_seconds += chunk.size / rate
                if stream is None:
                    self.collected.append(chunk)
                else:
                    stream.write(chunk.reshape(-1, 1))
        except BaseException as e:
            self.error = e
        finally:
            if stream is not None:
                if self._abort.is_set():
                    stream.abort()
                else:
                    stream.stop()  # returns once the buffered audio has played
                stream.close()
            self._done.set()
