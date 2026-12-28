"""speakbench: practise speaking a language with a local STT -> LLM -> TTS loop.

    uv run speakbench --lang fr --level A2

Press Enter to speak and Enter again to stop; or type a sentence instead.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .audio import Recorder, SpeechOutput, read_wav, resample, write_wav
from .config import (
    CEFR_LEVELS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_URL,
    DEFAULT_STT_URL,
    LANGUAGES,
    NATIVE_LANGUAGE_NAMES,
    PHONON_CHECKPOINT,
    PROJECT_DIR,
    STT_SAMPLE_RATE,
)
from .llm import LLMClient
from .stt import STTClient, Transcript
from .tts import TTS_DEVICES, Speaker
from .tutor import GENDERS, OPENING_MESSAGE, Feedback, SentenceSplitter, conversation_prompt, feedback_messages
from .voices import resolve as resolve_voice

COLOR = sys.stdout.isatty()


def paint(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if COLOR else text


def dim(text: str) -> str:
    return paint("2", text)


HELP = """  Enter      speak (Enter again to stop)
  any text   send it as if you had said it
  /r         repeat the last reply
  /slower    /faster   change the speaking pace
  /q         quit"""


class Session:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lang = LANGUAGES[args.lang]
        self.native = NATIVE_LANGUAGE_NAMES.get(args.native, args.native)
        self.llm = LLMClient(args.llm_url, args.llm_model, temperature=args.temperature)
        self.stt = STTClient(args.stt_url)
        self.speaker: Speaker | None = None
        system = conversation_prompt(self.lang, args.level, self.native, args.topic, args.gender,
                                     args.tutor_gender, tutor_name=args.voice)
        self.messages = [{"role": "system", "content": system}]
        self.slowness = args.slow
        self.turn_no = 0
        self.log = None
        if not args.no_log:
            path = PROJECT_DIR / "sessions" / f"{time.strftime('%Y%m%d-%H%M%S')}-{self.lang.code}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.log = path.open("a")

    # --- setup

    def preflight(self, need_stt: bool) -> bool:
        if problem := self.llm.check():
            print(paint("31", f"LLM server: {problem}"))
            print("Start it with ./servers.sh (or pass --llm-url).")
            return False
        stt_ok = True
        if need_stt and (problem := self.stt.check()):
            print(paint("33", f"STT server: {problem}"))
            print("Start it with ./servers.sh (or pass --stt-url). Until then, type your answers.")
            stt_ok = False
        if not self.args.mute:
            voice = self.args.voice
            try:
                speaker = Speaker(PHONON_CHECKPOINT, self.lang.code, voice, self.slowness,
                                  self.args.tts_threads, self.args.tts_device)
            except RuntimeError as e:
                print(paint("31", f"TTS: {e}"))
                return False
            try:
                speaker.warm_up()
            except OSError as e:  # a voice's first use downloads it from the catalog
                print(paint("31", f"TTS: cannot load voice {voice}: {e}"))
                return False
            print(dim(f"Phonon ready ({self.lang.code}, voice {voice}, {self.args.tutor_gender}, on {speaker.device})"))
            self.speaker = speaker
        self.stt_ok = stt_ok
        return True

    # --- one exchange

    def respond(self, said: str | None, source: str, t_end: float, stt_s: float | None = None,
                transcript: Transcript | None = None) -> None:
        """Send the learner's words (None for the opening), speak the reply, show feedback."""
        previous = self.messages[-1]["content"] if self.messages[-1]["role"] == "assistant" else None
        self.messages.append({"role": "user", "content": said if said is not None else OPENING_MESSAGE})
        self.turn_no += 1

        out = None
        if self.speaker is not None:
            out = SpeechOutput(self.speaker, device=self.args.output_device, to_file=self.args.out_dir is not None)
        splitter = SentenceSplitter(out.say if out else lambda s: None)

        t_llm = time.monotonic()
        first_token = None
        feedback: Feedback | None = None
        print(paint("1;36", "tutor › "), end="", flush=True)
        try:
            for piece in self.llm.stream(self.messages):
                if first_token is None:
                    first_token = time.monotonic()
                splitter.feed(piece)
                print(piece, end="", flush=True)
            splitter.close()
            print()
            t_llm_done = time.monotonic()
            reply = splitter.text.strip()
            self.messages.append({"role": "assistant", "content": reply})

            # Written feedback is requested while the reply is being spoken.
            if said is not None and not self.args.no_feedback:
                feedback = self.feedback(previous, said)
                self.show_feedback(feedback)
            if out:
                out.finish()
        except KeyboardInterrupt:
            if out:
                out.abort()
            print(paint("33", "\n[interrupted]"))
            if self.messages[-1]["role"] == "user":
                self.messages.pop()
            return

        if out and out.error:
            print(paint("31", f"[speech output failed: {out.error}]"))
        if out and self.args.out_dir is not None and out.collected:
            path = self.args.out_dir / f"turn-{self.turn_no:02d}-reply.wav"
            write_wav(path, np.concatenate(out.collected), out.speaker.sample_rate)
            print(dim(f"  saved {path}"))

        timings = {
            "stt_s": stt_s,
            "llm_first_token_s": round(first_token - t_llm, 3) if first_token else None,
            "llm_total_s": round(t_llm_done - t_llm, 3),
            "first_audio_s": round(out.first_audio_at - t_end, 3) if out and out.first_audio_at else None,
            "reply_audio_s": round(out.audio_seconds, 2) if out else None,
        }
        parts = []
        if stt_s is not None:
            parts.append(f"stt {stt_s:.2f}s")
        if timings["llm_first_token_s"] is not None:
            parts.append(f"llm first token {timings['llm_first_token_s']:.2f}s")
        if timings["first_audio_s"] is not None:
            label = "first audio" if said is None else "first audio after you stopped"
            parts.append(f"{label} {timings['first_audio_s']:.2f}s")
        print(dim("  " + " · ".join(parts)))

        if self.log:
            self.log.write(json.dumps({
                "turn": self.turn_no, "source": source, "said": said, "reply": reply,
                "words": [w.__dict__ for w in transcript.words] if transcript else None,
                "feedback": feedback.__dict__ if feedback else None, "timings": timings,
            }, ensure_ascii=False) + "\n")
            self.log.flush()

    def feedback(self, previous: str | None, said: str) -> Feedback | None:
        try:
            messages, schema = feedback_messages(self.lang, self.args.level, self.native, previous, said,
                                                 self.args.gender, self.args.tutor_gender)
            raw = self.llm.json(messages, schema, temperature=0.0)
            return Feedback.from_json(raw, said, self.native)
        except Exception as e:
            print(dim(f"  [feedback unavailable: {e}]"))
            return None

    def show_feedback(self, fb: Feedback | None) -> None:
        if fb is None:
            return
        if fb.has_mistakes:
            print(paint("33", "  ✎ ") + paint("1", fb.corrected))
            if fb.explanation:
                print(paint("33", "    ") + fb.explanation)
        else:
            print(paint("32", "  ✓ correct"))
        if fb.more_natural:
            print(dim("    more natural: ") + fb.more_natural)

    # --- input

    def hear(self, pcm: np.ndarray, source: str, t_end: float) -> None:
        if pcm.size < STT_SAMPLE_RATE * 0.3:
            print(dim("  (too short, try again)"))
            return
        t0 = time.monotonic()
        try:
            transcript = self.stt.transcribe(pcm, STT_SAMPLE_RATE, self.lang.code)
        except Exception as e:
            print(paint("31", f"  [STT failed: {e}]"))
            return
        stt_s = round(time.monotonic() - t0, 3)
        if not transcript.text:
            print(dim("  (heard nothing, try again)"))
            return
        print(paint("1;35", "you   › ") + transcript.text)
        if transcript.language and transcript.language.split("-")[0] not in (self.lang.code, "und"):
            print(paint("33", f"    (this was recognized as {transcript.language})"))
        self.respond(transcript.text, source, t_end, stt_s, transcript)

    def repeat_last(self) -> None:
        last = next((m["content"] for m in reversed(self.messages) if m["role"] == "assistant"), None)
        if not last or not self.speaker:
            return
        out = SpeechOutput(self.speaker, device=self.args.output_device)
        splitter = SentenceSplitter(out.say)
        splitter.feed(last)
        splitter.close()
        try:
            out.finish()
        except KeyboardInterrupt:
            out.abort()

    def change_pace(self, delta: float) -> None:
        self.slowness = round(max(-0.6, min(1.0, self.slowness + delta)), 2)
        if self.speaker:
            self.speaker.set_slowness(self.slowness)
        print(dim(f"  pace: {self.slowness:+.2f} (positive is slower)"))

    def interactive(self) -> None:
        recorder = Recorder(STT_SAMPLE_RATE, self.args.input_device) if self.stt_ok else None
        print(dim(HELP))
        while True:
            try:
                line = input(paint("1", "\n[Enter] speak › "))
            except (EOFError, KeyboardInterrupt):
                print()
                break
            cmd = line.strip()
            if cmd in ("/q", "/quit", "/exit"):
                break
            if cmd in ("/h", "/help", "?"):
                print(HELP)
            elif cmd == "/r":
                self.repeat_last()
            elif cmd == "/slower":
                self.change_pace(+0.15)
            elif cmd == "/faster":
                self.change_pace(-0.15)
            elif cmd.startswith("/"):
                print(dim("  unknown command; /h for help"))
            elif cmd:
                self.respond(cmd, "text", time.monotonic())
            elif recorder is None:
                print(dim("  speech input is off (STT server not reachable): type your answer"))
            else:
                pcm = recorder.record_until_enter()
                self.hear(pcm, "mic", time.monotonic())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lang", choices=sorted(LANGUAGES), default="fr", help="language to practise (default fr)")
    p.add_argument("--level", choices=CEFR_LEVELS, default="A2", help="your CEFR level (default A2)")
    p.add_argument("--native", default="en", help="language of the written feedback, a code such as en or uk, or a name (default en)")
    p.add_argument("--gender", choices=GENDERS, default="unspecified",
                   help="your gender, for the masculine or feminine forms that refer to you, e.g. French "
                        "'je suis allé' or 'allée'; unspecified accepts both (default unspecified)")
    p.add_argument("--topic", help="what to talk about, e.g. 'ordering in a café'")
    p.add_argument("--tutor-gender", choices=("female", "male"),
                   help="the tutor's gender: picks the language's woman's or man's voice, and the forms the "
                        "tutor uses about itself, e.g. French 'je suis allée' or 'allé' (default female, or "
                        "the gender of --voice)")
    p.add_argument("--voice", help="a Phonon catalog voice; its gender sets the tutor's (default: one per "
                                   "language and gender)")
    p.add_argument("--slow", type=float, default=0.0, help="speaking pace: positive is slower, e.g. 0.3 (default 0)")
    p.add_argument("--llm-url", default=DEFAULT_LLM_URL, help=f"llama-server URL (default {DEFAULT_LLM_URL})")
    p.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help="model name in requests (llama-server --alias)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--stt-url", default=DEFAULT_STT_URL, help=f"transcription server URL (default {DEFAULT_STT_URL})")
    p.add_argument("--input-device", help="microphone (index or name; see python -m sounddevice)")
    p.add_argument("--output-device", help="speakers (index or name)")
    p.add_argument("--tts-device", choices=TTS_DEVICES, default="auto",
                   help="where Phonon runs: cpu, cuda (needs a CUDA build of ptts), or auto: cuda when "
                        "available, else cpu (default auto)")
    p.add_argument("--tts-threads", type=int, default=4, help="CPU threads for Phonon (default 4)")
    p.add_argument("--no-feedback", action="store_true", help="skip the written corrections")
    p.add_argument("--no-opening", action="store_true", help="do not let the tutor speak first")
    p.add_argument("--mute", action="store_true", help="no speech output, text only")
    p.add_argument("--no-log", action="store_true", help="do not write sessions/*.jsonl")
    batch = p.add_argument_group("non-interactive runs (for testing and benchmarks)")
    batch.add_argument("--say", action="append", default=[], metavar="TEXT", help="a typed turn; repeatable")
    batch.add_argument("--wav", action="append", default=[], type=Path, metavar="FILE", help="a spoken turn from a 16-bit WAV file; repeatable")
    batch.add_argument("--out-dir", type=Path, help="write each reply to a WAV file here instead of playing it")
    args = p.parse_args()

    for attr in ("input_device", "output_device"):
        value = getattr(args, attr)
        if value is not None and value.isdigit():
            setattr(args, attr, int(value))
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        args.voice, args.tutor_gender = resolve_voice(LANGUAGES[args.lang], args.voice, args.tutor_gender)
    except ValueError as e:
        p.error(str(e))

    session = Session(args)
    batch_run = bool(args.say or args.wav)
    if not session.preflight(need_stt=bool(args.wav) or not batch_run):
        sys.exit(1)
    if args.wav and not session.stt_ok:
        sys.exit(1)

    print(paint("1", f"\n{session.lang.name} practice · level {args.level} · feedback in {session.native}"
                + (f" · {args.gender} learner" if args.gender != "unspecified" else "")
                + f" · tutor {args.voice}" + (f" ({args.tutor_gender})" if args.tutor_gender != "unspecified" else "")
                + (f" · topic: {args.topic}" if args.topic else "")))
    if not args.no_opening:
        session.respond(None, "opening", time.monotonic())

    if batch_run:
        for text in args.say:
            print(paint("1;35", "you   › ") + text)
            session.respond(text, "text", time.monotonic())
        for path in args.wav:
            pcm, rate = read_wav(path)
            session.hear(resample(pcm, rate, STT_SAMPLE_RATE), f"wav:{path}", time.monotonic())
    else:
        session.interactive()


if __name__ == "__main__":
    main()
