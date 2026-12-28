"""Compare transcription servers on learner-like sentences, without a microphone.

Synthesizes each sentence once with Phonon (cached as WAV files), then sends it
to every endpoint several times, and reports latency and word error rate.

    uv run speakbench-stt nemo=http://127.0.0.1:8091 speechcpp=http://127.0.0.1:8092
"""

from __future__ import annotations

import argparse
import re
import statistics
import time
import unicodedata
from pathlib import Path

from .audio import read_wav, resample, write_wav
from .config import LANGUAGES, PHONON_CHECKPOINT, PROJECT_DIR, STT_SAMPLE_RATE
from .stt import STTClient
from .tts import Speaker

SENTENCES = {
    "en": ["Yesterday I have went to the shop and buyed some bread.",
           "I live here since five years, and I work at a small company."],
    "fr": ["Hier je suis allé au cinéma avec mon amis et nous avons regardé un film très drôle.",
           "Ce week-end je vais chez mes parents et nous allons cuisiner ensemble."],
    "de": ["Ich spiele gern Fußball und ich gehe in die Kino am Wochenende.",
           "Ich wohne in einer kleinen Wohnung in der Nähe vom Bahnhof."],
    "es": ["Me gusta mucho la paella pero yo soy no un buen cocinero.",
           "El fin de semana fui a la playa con mis amigos y nadamos mucho."],
    "pt": ["Minha comida favorito é feijoada porque ela é muito gostoso.",
           "Ontem eu fui no mercado e comprei muitas frutas."],
}


def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).casefold()
    return re.sub(r"[^\w\s']", " ", text).split()


def wer(ref: str, hyp: str) -> float:
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(1, len(r))


def samples(cache: Path) -> list[tuple[str, str, Path]]:
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for code, sentences in SENTENCES.items():
        speaker = None
        for i, text in enumerate(sentences):
            path = cache / f"{code}-{i}.wav"
            if not path.exists():
                if speaker is None:
                    speaker = Speaker(PHONON_CHECKPOINT, code, LANGUAGES[code].voice())
                pcm = speaker.tts.synth(text, voice=speaker.voice)
                write_wav(path, resample(pcm, speaker.sample_rate, STT_SAMPLE_RATE), STT_SAMPLE_RATE)
            out.append((code, text, path))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("endpoints", nargs="+", help="NAME=URL of a transcription server")
    p.add_argument("--runs", type=int, default=5, help="requests per sentence and endpoint (default 5)")
    p.add_argument("--cache", type=Path, default=PROJECT_DIR / "sessions" / "stt-samples")
    args = p.parse_args()

    items = samples(args.cache)
    results = []
    for spec in args.endpoints:
        name, _, url = spec.partition("=")
        stt = STTClient(url)
        if problem := stt.check():
            raise SystemExit(f"{name}: {problem}")
        print(f"== {name} ({url})")
        latencies, errors = [], []
        for code, ref, path in items:
            pcm, rate = read_wav(path)
            tr = stt.transcribe(pcm, rate, code)  # warm-up
            times = []
            for _ in range(args.runs):
                t = time.monotonic()
                tr = stt.transcribe(pcm, rate, code)
                times.append(time.monotonic() - t)
            e = wer(ref, tr.text)
            latencies += times
            errors.append(e)
            print(f"  [{code}] {statistics.median(times) * 1000:6.0f} ms  WER {e:5.1%}  {pcm.size / rate:4.1f}s audio | {tr.text}")
        results.append((name, statistics.median(latencies), max(latencies), statistics.mean(errors)))

    print(f"\n{'server':<12} {'p50':>8} {'max':>8} {'WER':>7}")
    for name, p50, worst, e in results:
        print(f"{name:<12} {p50 * 1000:>6.0f}ms {worst * 1000:>6.0f}ms {e:>7.1%}")


if __name__ == "__main__":
    main()
