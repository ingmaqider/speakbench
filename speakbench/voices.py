"""Phonon's voice catalog, with each voice's gender.

`ptts.catalog_voices()` lists name, language and description only. The catalog's own
`voices.jsonl` also records gender, age and locale, so it is read from the Hugging Face
cache, at the revision ptts pins.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import ptts

from .config import Language


@dataclass(frozen=True)
class Voice:
    name: str
    language: str
    locale: str
    gender: str | None  # "female" or "male"; None for the English character voices
    age: str
    description: str


def _catalog_file() -> Path | None:
    catalog = ptts.DEFAULT_VOICE_CATALOG  # hf://gradium/phonon-voices@<revision>
    if not catalog.startswith("hf://") or "@" not in catalog:
        return None
    repo, revision = catalog.removeprefix("hf://").split("@", 1)
    hub = os.environ.get("HF_HUB_CACHE") or Path(
        os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub"
    return Path(hub) / f"models--{repo.replace('/', '--')}" / "snapshots" / revision / "voices.jsonl"


@cache
def catalog() -> dict[str, Voice]:
    """Voices by name. Empty if the catalog can't be read: genders are then unknown."""
    path = _catalog_file()
    if path is None:
        return {}
    if not path.exists():
        try:
            ptts.catalog_voices()  # downloads the catalog into the cache: no voice, no model
        except Exception:
            return {}
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except OSError:
        return {}
    return {
        r["name"]: Voice(r["name"], r.get("language", ""), r.get("locale", ""),
                         r.get("gender") if r.get("gender") in ("female", "male") else None,
                         r.get("age", ""), r.get("description", ""))
        for r in rows
    }


def voices_for(language: str) -> list[Voice]:
    return [v for v in catalog().values() if v.language == language]


def resolve(lang: Language, voice: str | None, gender: str | None) -> tuple[str, str]:
    """The voice to speak with, and the tutor's gender ("female", "male" or "unspecified").

    Without a voice, the language's default voice of `gender` (a woman's if not given).
    With one, the voice's gender from the catalog: `gender` must not contradict it.
    """
    if voice is None:
        gender = gender or "female"
        return lang.voice(gender), gender
    voices = catalog()
    if not voices:  # the catalog can't be read: trust what was given
        return voice, gender or "unspecified"
    found = voices.get(voice) or next((v for v in voices.values() if v.name.casefold() == voice.casefold()), None)
    if found is None:
        listed = ", ".join(f"{v.name} ({v.gender or '?'})" for v in voices_for(lang.code))
        raise ValueError(f"no voice {voice!r} in the Phonon catalog. {lang.name} voices: {listed}")
    if gender and found.gender and gender != found.gender:
        raise ValueError(f"{found.name} is a {found.gender} voice, but --tutor-gender is {gender}")
    return found.name, found.gender or gender or "unspecified"
