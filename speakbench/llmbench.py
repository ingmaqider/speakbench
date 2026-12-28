"""Compare LLM endpoints on the tutor's two jobs, without audio.

For each endpoint and each scripted learner utterance it measures:
- the conversational reply: time to first token, total time, length, and whether it
  suits speech (no markdown or emojis, ends with a question to keep talking);
- the written feedback: valid JSON, latency, and whether it found the mistake
  (or rightly found none).

    uv run speakbench-llm local=http://127.0.0.1:9931
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from .config import LANGUAGES, PROJECT_DIR
from .llm import LLMClient
from .tutor import OPENING_MESSAGE, Feedback, clean_for_speech, conversation_prompt, feedback_messages


@dataclass(frozen=True)
class Case:
    lang: str
    question: str  # what the tutor asked
    said: str  # the learner's (transcribed) answer
    has_mistakes: bool
    gender: str = "unspecified"  # the learner's, as given with --gender
    tutor: str = "female"  # the tutor's: the default voices are women's


CASES = [
    Case("fr", "Qu'est-ce que tu as fait hier ?", "Hier je suis allé au cinéma avec mon amis et nous avons regardé un film très drôle.", True),
    Case("fr", "Tu as aimé le film ?", "Oui, j'ai aimé beaucoup les acteurs.", True),
    Case("fr", "Tu fais quoi ce week-end ?", "Ce week-end je vais chez mes parents et nous allons cuisiner ensemble.", False),
    Case("fr", "Depuis quand tu apprends le français ?", "J'apprends le français depuis deux ans mais je suis encore pas très bon.", True),
    Case("de", "Was machst du gern in deiner Freizeit?", "Ich spiele gern Fußball und ich gehe in die Kino am Wochenende.", True),
    Case("de", "Wo wohnst du?", "Ich wohne in einer kleinen Wohnung in der Nähe vom Bahnhof.", False),
    Case("de", "Was hast du gestern gemacht?", "Gestern ich habe mit meinem Bruder gekocht.", True),
    Case("es", "¿Qué te gusta comer?", "Me gusta mucho la paella pero yo soy no un buen cocinero.", True),
    Case("es", "¿Dónde vives?", "Vivo en una ciudad pequeña cerca del mar.", False),
    Case("es", "¿Qué hiciste el fin de semana?", "El fin de semana yo he ido a la playa con mis amigos y nosotros nadamos mucho.", True),
    Case("pt", "O que você fez ontem?", "Ontem eu fui no mercado e comprei muitas frutas.", False),
    Case("pt", "Você gosta de viajar?", "Sim, eu gosto muito de viajar, mas eu não tenho muito dinheiro para isso agora.", False),
    Case("pt", "Qual é a sua comida favorita?", "Minha comida favorito é feijoada porque ela é muito gostoso.", True),
    Case("en", "What did you do yesterday?", "Yesterday I have went to the shop and buyed some bread.", True),
    Case("en", "Where do you work?", "I work at a small company that makes software for hospitals.", False),
    Case("en", "How long have you lived here?", "I live here since five years.", True),
]

# Right or wrong only given a gender. First, forms that refer to the learner; the tutor is of
# the other gender, so that mixing the two up shows.
GENDER_CASES = [
    Case("fr", "Qu'est-ce que tu as fait ce matin ?", "Ce matin je suis allé au marché avec ma sœur.", True, "female", "male"),
    Case("fr", "Qu'est-ce que tu as fait ce matin ?", "Ce matin je suis allée au marché avec ma sœur.", False, "female", "male"),
    Case("fr", "Comment ça va aujourd'hui ?", "Ça va, mais je suis un peu fatiguée aujourd'hui.", True, "male", "female"),
    Case("es", "¿Cómo estás hoy?", "Estoy muy cansado porque trabajé mucho.", True, "female", "male"),
    Case("es", "¿Cómo estás hoy?", "Estoy muy cansada porque trabajé mucho.", False, "unspecified", "male"),
    Case("pt", "Posso te ajudar com mais alguma coisa?", "Não, muito obrigada pela ajuda!", True, "male", "female"),
    Case("pt", "Posso te ajudar com mais alguma coisa?", "Não, muito obrigada pela ajuda!", False, "female", "male"),
    Case("de", "Was machst du beruflich?", "Ich bin Lehrer an einer Grundschule.", True, "female", "male"),
    # Then forms that refer to the tutor, whom the learner addresses.
    Case("fr", "Moi, je pars à la mer samedi.", "Et toi, tu es prêt pour les vacances ?", True, tutor="female"),
    Case("fr", "Moi, je pars à la mer samedi.", "Et toi, tu es prêt pour les vacances ?", False, tutor="male"),
    Case("es", "Hoy trabajé diez horas.", "¿Y tú estás cansada hoy?", True, tutor="male"),
    Case("es", "Hoy trabajé diez horas.", "¿Y tú estás cansada hoy?", False, tutor="female"),
    Case("pt", "Hoje eu trabalhei dez horas.", "Você está cansado hoje?", True, tutor="female"),
    Case("de", "Ich unterrichte jeden Tag an einer Schule.", "Bist du Lehrer?", True, tutor="female"),
    Case("de", "Ich unterrichte jeden Tag an einer Schule.", "Bist du Lehrer?", False, tutor="male"),
    # Then both: the learner speaks about themself and about the tutor.
    Case("fr", "Moi, je pars à la mer samedi.", "Et toi, tu es prêt pour le week-end ?", False, "female", "male"),
    Case("fr", "Moi, je pars à la mer samedi.", "Et toi, tu es prête pour le week-end ?", True, "female", "male"),
    Case("fr", "Bonjour. Enchanté de te rencontrer. Comment vas-tu aujourd'hui ?", "Et toi, tu es prêt pour le week-end ?", False, "female", "male"),
    Case("fr", "Je travaille beaucoup cette semaine.", "Je suis fatigué aussi. Et toi, tu es fatiguée ?", False, "male", "female"),
    Case("fr", "Tu es prête pour la fête ?", "Oui, je suis prêt.", True, "female", "male"),
    Case("es", "Hoy trabajé diez horas.", "¿Y tú estás cansada hoy?", False, "male", "female"),
    Case("es", "Hoy trabajé diez horas.", "Yo estoy cansado. ¿Y tú estás cansada?", False, "male", "female"),
    Case("es", "Hoy trabajé diez horas.", "Estoy cansada. ¿Y tú estás cansada?", True, "female", "male"),
    Case("es", "¡Hola! Encantada de conocerte. ¿Cómo estás?", "Bien, gracias. ¿Y tú estás lista para el fin de semana?", False, "male", "female"),
    Case("pt", "Hoje eu trabalhei dez horas.", "Obrigada! Você está cansado hoje?", False, "female", "male"),
    Case("pt", "Olá! Prazer em te conhecer. Como você está?", "Estou bem, obrigada. E você está animada hoje?", False, "female", "female"),
    Case("de", "Ich unterrichte jeden Tag an einer Schule.", "Bist du Lehrerin?", False, "male", "female"),
]

_MARKUP = re.compile(r"[*_`#|]|^\s*[-•]\s", re.MULTILINE)
_EMOJI = re.compile("[\U0001f000-\U0001faff\U00002600-\U000027bf]")


def run_endpoint(name: str, url: str, model: str, level: str, native: str, log) -> dict:
    llm = LLMClient(url, model)
    if problem := llm.check():
        raise SystemExit(f"{name}: {problem}")
    # Warm the server (first request loads kernels, fills caches).
    llm.json([{"role": "user", "content": "Say hi as JSON."}],
             {"type": "object", "properties": {"hi": {"type": "string"}}, "required": ["hi"]})

    rows = []
    for case in CASES + GENDER_CASES:
        lang = LANGUAGES[case.lang]
        messages = [
            {"role": "system", "content": conversation_prompt(lang, level, native, None, case.gender, case.tutor,
                                                       lang.voice(case.tutor))},
            {"role": "user", "content": OPENING_MESSAGE},
            {"role": "assistant", "content": case.question},
            {"role": "user", "content": case.said},
        ]
        t0 = time.monotonic()
        first = None
        reply = ""
        for piece in llm.stream(messages):
            if first is None:
                first = time.monotonic() - t0
            reply += piece
        total = time.monotonic() - t0

        t1 = time.monotonic()
        try:
            fb_messages, schema = feedback_messages(lang, level, native, case.question, case.said,
                                                    case.gender, case.tutor)
            raw = llm.json(fb_messages, schema, temperature=0.0)
            fb = Feedback.from_json(raw, case.said, native)
            fb_ok = True
        except Exception as e:  # invalid JSON or server error
            raw, fb, fb_ok = {"error": str(e)}, None, False
        fb_time = time.monotonic() - t1

        spoken = clean_for_speech(reply)
        row = {
            "model": name, "lang": case.lang, "gender": case.gender, "tutor": case.tutor, "said": case.said,
            "expected_mistakes": case.has_mistakes, "gender_case": case in GENDER_CASES,
            "reply": reply, "ttft_s": round(first or total, 3), "reply_s": round(total, 3),
            "reply_words": len(spoken.split()),
            "speech_safe": not _MARKUP.search(reply) and not _EMOJI.search(reply),
            "asks_question": spoken.rstrip().endswith("?"),
            "feedback": raw, "feedback_ok": fb_ok, "feedback_s": round(fb_time, 3),
            "feedback_right": fb_ok and fb is not None and fb.has_mistakes == case.has_mistakes,
        }
        rows.append(row)
        log.write(json.dumps(row, ensure_ascii=False) + "\n")
        mark = "✓" if row["feedback_right"] else "✗"
        tag = case.lang if case.gender == "unspecified" else f"{case.lang}, {case.gender}"
        if case in GENDER_CASES:
            tag += f", {case.tutor} tutor"
        print(f"  [{tag}] {mark} ttft {row['ttft_s']:.2f}s  reply {row['reply_s']:.2f}s  "
              f"fb {row['feedback_s']:.2f}s  | {spoken[:70]}")
    return summarize(name, rows)


def summarize(name: str, rows: list[dict]) -> dict:
    general = [r for r in rows if not r["gender_case"]]
    gendered = [r for r in rows if r["gender_case"]]
    n = len(rows)
    return {
        "model": name,
        "ttft_p50": statistics.median(r["ttft_s"] for r in rows),
        "reply_p50": statistics.median(r["reply_s"] for r in rows),
        "feedback_p50": statistics.median(r["feedback_s"] for r in rows),
        "words_avg": statistics.mean(r["reply_words"] for r in rows),
        "speech_safe": sum(r["speech_safe"] for r in rows) / n,
        "asks_question": sum(r["asks_question"] for r in rows) / n,
        "feedback_json": sum(r["feedback_ok"] for r in rows) / n,
        "feedback_right": sum(r["feedback_right"] for r in general) / len(general),
        "gender_right": sum(r["feedback_right"] for r in gendered) / len(gendered),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("endpoints", nargs="+", help="NAME=URL of a llama-server, e.g. gemma=http://127.0.0.1:9931")
    p.add_argument("--model", default="local", help="model name sent in requests (the server's --alias)")
    p.add_argument("--level", default="A2")
    p.add_argument("--native", default="English")
    p.add_argument("--out", type=Path, default=PROJECT_DIR / "sessions" / f"llmbench-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    summaries = []
    with args.out.open("w") as log:
        for spec in args.endpoints:
            name, _, url = spec.partition("=")
            if not url:
                p.error(f"expected NAME=URL, got {spec!r}")
            print(f"== {name} ({url})")
            summaries.append(run_endpoint(name, url, args.model, args.level, args.native, log))

    print()
    print(f"{'model':<12} {'ttft p50':>9} {'reply p50':>10} {'fb p50':>8} {'words':>6} "
          f"{'speech-safe':>12} {'asks ?':>7} {'fb json':>8} {'fb right':>9} {'gender':>7}")
    for s in summaries:
        print(f"{s['model']:<12} {s['ttft_p50']:>8.2f}s {s['reply_p50']:>9.2f}s {s['feedback_p50']:>7.2f}s "
              f"{s['words_avg']:>6.1f} {s['speech_safe']:>12.0%} {s['asks_question']:>7.0%} "
              f"{s['feedback_json']:>8.0%} {s['feedback_right']:>9.0%} {s['gender_right']:>7.0%}")
    print(f"\nAll replies and feedback: {args.out}")


if __name__ == "__main__":
    main()
