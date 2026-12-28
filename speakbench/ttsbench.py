"""Measure Phonon on each device this `ptts` build has, on the tutor's kind of sentences.

For each device: time to the first audio chunk, speed (seconds of audio per second of
compute), and CPU time spent per second of audio.

    uv run speakbench-tts                 # every device this build has
    uv run speakbench-tts --devices cuda --runs 10
"""

from __future__ import annotations

import argparse
import statistics
import time

import ptts

from .config import LANGUAGES, PHONON_CHECKPOINT
from .tts import Speaker, available_devices

# A short reply sentence and a longer one per language, as the tutor writes them.
SENTENCES = {
    "en": ["That sounds nice.", "Did you buy anything else at the shop, or did you go straight home afterwards?"],
    "fr": ["C'est super !", "Qu'est-ce que tu aimes le plus dans ta ville, et qu'est-ce que tu voudrais changer ?"],
    "de": ["Das ist schön.", "Welche Mannschaft spielst du am liebsten, und wie oft gehst du am Wochenende ins Kino?"],
    "es": ["¡Qué bien!", "¿A qué playa fuiste con tus amigos, y cuánto tiempo os quedasteis allí nadando?"],
    "pt": ["Que legal!", "Você gosta de cozinhar feijoada em casa, ou prefere comer num restaurante com amigos?"],
}


def bench_device(device: str, runs: int, threads: int) -> dict:
    ttfb, audio_s, wall_s, cpu_s = [], 0.0, 0.0, 0.0
    load_s = 0.0
    where = "?"
    for code, sentences in SENTENCES.items():
        t = time.monotonic()
        speaker = Speaker(PHONON_CHECKPOINT, code, LANGUAGES[code].voice(), threads=threads, device=device)
        load_s = max(load_s, time.monotonic() - t)
        where = speaker.device
        for _ in range(2):
            speaker.warm_up()
        for text in sentences:
            for _ in range(runs):
                c0, t0 = time.process_time(), time.monotonic()
                first, samples = None, 0
                for chunk in speaker.stream(text):
                    if first is None:
                        first = time.monotonic() - t0
                    samples += chunk.size
                wall_s += time.monotonic() - t0
                cpu_s += time.process_time() - c0
                audio_s += samples / speaker.sample_rate
                ttfb.append(first or 0.0)
    return {
        "device": where,
        "load_s": load_s,
        "ttfb_p50": statistics.median(ttfb),
        "ttfb_p90": statistics.quantiles(ttfb, n=10)[-1],
        "speed": audio_s / wall_s,
        "cpu_per_audio_s": cpu_s / audio_s,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=None,
                   help="devices to measure (default: all this build has)")
    p.add_argument("--runs", type=int, default=5, help="runs per sentence (default 5)")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for ptts (default 4)")
    p.add_argument("--label", default="", help="a name for this ptts build in the output")
    args = p.parse_args()

    info = ptts.build_info()
    print(f"ptts {info['version']} {args.label} · devices {info['devices']} · "
          f"avx {info.get('avx')} · {args.threads} threads")
    devices = args.devices or available_devices()
    print(f"{'device':<14} {'load':>6} {'first chunk p50':>16} {'p90':>7} {'speed':>8} {'CPU s / audio s':>16}")
    for device in devices:
        r = bench_device(device, args.runs, args.threads)
        print(f"{r['device']:<14} {r['load_s']:>5.2f}s {r['ttfb_p50'] * 1000:>14.0f}ms "
              f"{r['ttfb_p90'] * 1000:>5.0f}ms {r['speed']:>7.1f}x {r['cpu_per_audio_s']:>16.3f}")


if __name__ == "__main__":
    main()
