"""Languages, default endpoints and paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Phonon checkpoint folder: config.json + tokenizer.json from the HF repo, and a
# symlink to the local weights in ~/models (see README).
PHONON_CHECKPOINT = PROJECT_DIR / "checkpoints" / "phonon-40m-multilingual"

# llama-server (this build listens on 9931 by default) and nemo-speech serve.
DEFAULT_LLM_URL = "http://127.0.0.1:9931"
DEFAULT_STT_URL = "http://127.0.0.1:8091"
DEFAULT_LLM_MODEL = "local"

STT_SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    female_voice: str  # default voices, from the gradium/phonon-voices catalog
    male_voice: str

    def voice(self, gender: str = "female") -> str:
        return self.male_voice if gender == "male" else self.female_voice


# The languages both models cover: Phonon 40m multilingual speaks these five,
# and Parakeet TDT 0.6B v3 recognizes all of them (among 25 European languages).
LANGUAGES: dict[str, Language] = {
    "en": Language("en", "English", "Hadley", "Preston"),
    "fr": Language("fr", "French", "Tiphaine", "Lucien"),
    "de": Language("de", "German", "Josefine", "Henrik"),
    "es": Language("es", "Spanish", "Nerea", "Iker"),
    "pt": Language("pt", "Brazilian Portuguese", "Flávia", "Vitor"),
}

# Languages the feedback can be written in (the LLM handles many more; the
# names just go into the prompt).
NATIVE_LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "it": "Italian",
    "pl": "Polish",
    "uk": "Ukrainian",
    "ru": "Russian",
    "nl": "Dutch",
    "ja": "Japanese",
    "zh": "Chinese",
    "ko": "Korean",
    "ar": "Arabic",
    "tr": "Turkish",
}

CEFR_LEVELS = ("A1", "A2", "B1", "B2", "C1", "C2")
