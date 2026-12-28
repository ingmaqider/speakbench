"""The tutor's prompts, the feedback schema, and splitting a streamed reply into sentences."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from .config import Language

OPENING_MESSAGE = "[The learner has just joined. Greet them briefly and ask one easy opening question.]"

# --- Gender: the learner's and the tutor's decide the masculine or feminine forms that refer to them.

GENDERS = ("unspecified", "female", "male")
_PERSON = {"female": "a woman", "male": "a man"}

# Masculine and feminine forms, per language: addressing the learner, and the learner
# speaking about themself. English has hardly any such forms.
_ADDRESS_FORMS = {
    "fr": ("tu es prêt", "tu es prête"),
    "de": ("du bist ein guter Koch", "du bist eine gute Köchin"),
    "es": ("¿estás cansado?", "¿estás cansada?"),
    "pt": ("você está cansado", "você está cansada"),
}
_SELF_FORMS = {
    "fr": ("je suis allé", "je suis allée"),
    "de": ("ich bin Student", "ich bin Studentin"),
    "es": ("estoy cansado", "estoy cansada"),
    "pt": ("obrigado", "obrigada"),
}


def _pick(forms: dict, lang: Language, gender: str) -> tuple[str, str] | None:
    """(right form, wrong form) for this gender, if the language has the pair."""
    pair = forms.get(lang.code)
    if pair is None:
        return None
    masculine, feminine = pair
    return (feminine, masculine) if gender == "female" else (masculine, feminine)


def _address_rule(lang: Language, gender: str) -> str:
    if gender == "unspecified":
        if lang.code not in _ADDRESS_FORMS:
            return ""
        return ("\n- The learner's gender is not known: when you address them, prefer phrasings "
                "that need no masculine or feminine form.")
    person, kind = ("a woman", "feminine") if gender == "female" else ("a man", "masculine")
    rule = f"\n- The learner is {person}: use {kind} forms when you address or describe the learner"
    if pair := _pick(_ADDRESS_FORMS, lang, gender):
        rule += f", e.g. '{pair[0]}', not '{pair[1]}'"
    return rule + "."


def _self_rule(lang: Language, gender: str) -> str:
    if gender == "unspecified":
        if lang.code not in _SELF_FORMS:
            return ""
        m, f = _SELF_FORMS[lang.code]
        return ("\nThe learner's gender is not known: masculine and feminine forms that refer to the learner "
                f"are both correct (e.g. '{m}' and '{f}').")
    person, kind, self_ = ("a woman", "feminine", "herself") if gender == "female" else ("a man", "masculine", "himself")
    rule = f"\nThe learner is {person}: words that refer to {self_} take {kind} forms"
    if pair := _pick(_SELF_FORMS, lang, gender):
        rule += f" ('{pair[0]}', not '{pair[1]}'), and the other form is a mistake"
    return rule + "."


def _tutor_rule(lang: Language, tutor_gender: str) -> str:
    """The tutor's own gender: its voice is a woman's or a man's, and what it says should match."""
    if tutor_gender not in ("female", "male"):
        return ""
    person, kind = ("a woman", "feminine") if tutor_gender == "female" else ("a man", "masculine")
    rule = f"\n- You are {person}: use {kind} forms when you speak about yourself"
    if pair := _pick(_SELF_FORMS, lang, tutor_gender):
        rule += f", e.g. '{pair[0]}', not '{pair[1]}'"
    return rule + "."


def _partner_rule(lang: Language, tutor_gender: str) -> str:
    """The tutor's gender, for the learner's words about the tutor ("tu es prête ?")."""
    if tutor_gender not in ("female", "male"):
        return ""
    person, kind = ("a woman", "feminine") if tutor_gender == "female" else ("a man", "masculine")
    # Without the last sentence, Gemma 4 E2B let a man's "obrigada" pass when the partner was a woman.
    rule = f"\nThe conversation partner is {person}: when the learner says 'you' to the partner, {kind} forms are right"
    if pair := _pick(_ADDRESS_FORMS, lang, tutor_gender):
        rule += f" ('{pair[0]}', not '{pair[1]}')"
    return rule + ". Words about the learner themself still follow the learner's gender."


def conversation_prompt(lang: Language, level: str, native: str, topic: str | None,
                        gender: str = "unspecified", tutor_gender: str = "unspecified",
                        tutor_name: str | None = None) -> str:
    topic_line = f"\nConversation topic: {topic}." if topic else ""
    # The voice's name: without it, Gemma made up names ("Me llamo Ana" in Nerea's voice).
    you = f"{tutor_name}, a friendly" if tutor_name else "a friendly"
    return f"""You are {you} {lang.name} conversation partner. You help a learner practise speaking {lang.name}.
Learner level: {level} (CEFR). Learner's native language: {native}.{topic_line}

How to reply:
- Always reply in {lang.name}, with vocabulary and grammar a {level} learner understands.
- Keep it short, as in a real spoken conversation: one to three sentences. End with a question or prompt that keeps the conversation going.
- Your reply is read aloud by a speech synthesizer: plain sentences only. No markdown, emojis, lists, brackets or phonetic notation.
- The learner's messages are automatic transcripts of their speech: if a word looks misheard, guess what they meant.
- When the learner makes a mistake, reuse the correct form naturally in your reply instead of lecturing; written corrections are given separately.{_tutor_rule(lang, tutor_gender)}{_address_rule(lang, gender)}"""


# --- Feedback: a separate, schema-constrained request about the learner's last utterance.

def _explanation_key(native: str) -> str:
    # Naming the field after the language keeps a small model writing in it: with a plain
    # "explanation" key, Gemma 4 E2B mostly answered in the language being learned.
    return "explanation_in_" + re.sub(r"\W+", "_", native).strip("_")


def feedback_messages(lang: Language, level: str, native: str, previous: str | None,
                      said: str, gender: str = "unspecified",
                      tutor_gender: str = "unspecified") -> tuple[list[dict], dict]:
    """The messages and JSON schema of a feedback request about one utterance."""
    key = _explanation_key(native)
    schema = {
        "type": "object",
        "properties": {
            "has_mistakes": {"type": "boolean"},
            "corrected": {"type": "string"},
            key: {"type": "string"},
            "more_natural": {"type": "string"},
        },
        "required": ["has_mistakes", "corrected", key, "more_natural"],
        "additionalProperties": False,
    }
    system = f"""You are an attentive {lang.name} teacher. You check one spoken sentence of a {level} (CEFR) learner of {lang.name}, whose native language is {native}.
The sentence is an automatic transcript of their speech: punctuation and capitalization are not mistakes. Judge grammar, vocabulary and word choice only.{_self_rule(lang, gender)}{_partner_rule(lang, tutor_gender)}
Answer in JSON:
- has_mistakes: true if a {lang.name} teacher would correct something.
- corrected: the learner's sentence with only the mistakes fixed, in {lang.name}; the sentence unchanged if there are none.
- {key}: in {native}, at most 25 words, what was wrong and why; empty if there are no mistakes.
- more_natural: a more natural way a native speaker would say it, in {lang.name}; empty if the sentence is already natural."""
    context = f'The conversation partner said: "{previous}"\n' if previous else ""
    # With both genders known, a reminder next to the sentence keeps a small model from giving the
    # learner's gender to "you" (in a test, mixed cases went from 18 to 21 right out of 24). With
    # only the partner's known, it made Gemma give the partner's gender to "I".
    reminder = ""
    if gender in ("female", "male"):
        who = [f"the learner is {_PERSON[gender]}"]
        if tutor_gender in ("female", "male"):
            who.append(f"the conversation partner is {_PERSON[tutor_gender]}")
        reminder = f"\n(Remember: {', '.join(who)}.)"
    user = f'{context}The learner answered: "{said}"{reminder}\nWrite the explanation in {native}.'
    return [{"role": "system", "content": system}, {"role": "user", "content": user}], schema


@dataclass
class Feedback:
    has_mistakes: bool
    corrected: str
    explanation: str
    more_natural: str

    @classmethod
    def from_json(cls, data: dict, said: str, native: str) -> Feedback:
        fb = cls(
            has_mistakes=bool(data.get("has_mistakes")),
            corrected=str(data.get("corrected", "")).strip(),
            explanation=str(data.get(_explanation_key(native), "")).strip(),
            more_natural=str(data.get("more_natural", "")).strip(),
        )
        # A small model often "corrects" only punctuation or capitals: not a mistake in speech.
        if fb.has_mistakes and _words(fb.corrected) == _words(said):
            fb.has_mistakes = False
            fb.explanation = ""
        if _words(fb.more_natural) in (_words(said), _words(fb.corrected)):
            fb.more_natural = ""
        return fb


def _words(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    text = re.sub(r"[^\w\s']", " ", text)
    return " ".join(text.split())


# --- Splitting the streamed reply into sentences for the synthesizer.

# A sentence ends at . ! ? or … (with any closing quotes or brackets), followed by whitespace.
_SENTENCE_END = re.compile(r"""[.!?…]+["'»”’)\]]*\s+""")
_MARKDOWN = re.compile(r"[*_`#>|~]+")
_EMOJI = re.compile("[\U0001f000-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff‍️]+")


def clean_for_speech(text: str) -> str:
    """Strip what a speech synthesizer should not read: markdown, emojis, list bullets."""
    text = _EMOJI.sub("", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.MULTILINE)
    text = _MARKDOWN.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


class SentenceSplitter:
    """Takes a streamed reply piece by piece and calls `on_sentence` with each sentence
    as soon as it is complete, so speech can start before the reply is finished."""

    def __init__(self, on_sentence: Callable[[str], None]):
        self._on_sentence = on_sentence
        self._pending = ""
        self.text = ""

    def feed(self, delta: str) -> None:
        self.text += delta
        self._pending += delta
        start = 0
        for match in _SENTENCE_END.finditer(self._pending):
            self._emit(self._pending[start : match.end()])
            start = match.end()
        rest = self._pending[start:]
        if "\n" in rest:  # a line break ends a sentence too
            head, _, rest = rest.rpartition("\n")
            self._emit(head)
        self._pending = rest

    def close(self) -> None:
        self._emit(self._pending)
        self._pending = ""

    def _emit(self, chunk: str) -> None:
        sentence = clean_for_speech(chunk)
        if sentence:
            self._on_sentence(sentence)
