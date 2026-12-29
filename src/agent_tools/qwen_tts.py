"""Qwen3-TTS (12Hz, 1.7B, CustomVoice) through qwentts.cpp: the Agent Hub's Listen voice.

Runs only inside the office cluster's container (``docker/qwen-tts``), on a CUDA card, never as a
local engine: on a processor it is several times slower than speech. One text is read in parts of a
few sentences, because time and memory grow with the length of a part, and because each part then
gets its own language: the owner's messages mix Russian and English.
"""

from __future__ import annotations

import importlib
import os
import re
import threading
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from agent_tools.audio import concat_audio, wav_bytes

QWEN_SAMPLE_RATE = 24_000
QWEN_FRAMES_PER_SECOND = 12.5
MAX_PART_CHARACTERS = 300
PART_PAUSE_SECONDS = 0.15
# Measured on 2026-12-29: 0.06 to 0.09 s of sound per character. A part that runs far beyond that is
# the model losing its way (it repeats or hums), so it is stopped there and read once more.
MAX_SECONDS_PER_CHARACTER = 0.2
SPARE_SECONDS = 4.0
ATTEMPTS = 3
QUIET_PEAK = 0.01
# Good readings are sound for well over half of their time, pauses included.
SOUND_WINDOW = QWEN_SAMPLE_RATE // 50
MIN_SOUNDING_SHARE = 0.4

ENV_QWEN_TALKER = "AGENT_TOOLS_QWEN_TALKER"
ENV_QWEN_CODEC = "AGENT_TOOLS_QWEN_CODEC"

_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n+")
_SILENT_MARKS = frozenset(".…!?,;:\"'`«»“”„()[]{}*_#~|^•·–—")
_CLAUSE_END = re.compile(r"(?<=[,;:—–])\s+")


class QwenSynthesisError(RuntimeError):
    pass


class QwenRuntime(Protocol):
    """What is used of ``qwentts_cpp.QwenTTS``; tests stand in for it."""

    def stream(self, **options: Any) -> Iterator[tuple[np.ndarray, int]]: ...


@dataclass(frozen=True)
class QwenReading:
    wav: bytes
    parts: int
    language: str


@dataclass(frozen=True)
class Part:
    text: str
    language: str


def split_for_reading(text: str, *, limit: int = MAX_PART_CHARACTERS) -> list[Part]:
    """Whole sentences, joined up to ``limit``; a longer one is cut at a clause, then at a space.

    A change of language starts a new part. Numbers and signs have none of their own: the "1." of a
    Russian list is read in Russian.
    """
    texts: list[str] = []
    languages: list[str | None] = []
    for sentence in _pieces(text, limit):
        language = language_of(sentence)
        fits = bool(texts) and len(texts[-1]) + 1 + len(sentence) <= limit
        if fits and (language is None or languages[-1] in (None, language)):
            texts[-1] = f"{texts[-1]} {sentence}"
            languages[-1] = languages[-1] or language
        else:
            texts.append(sentence)
            languages.append(language)
    parts: list[Part] = []
    for index, language in enumerate(languages):
        known = language or (parts[-1].language if parts else None)
        following = next((later for later in languages[index:] if later), "english")
        parts.append(Part(texts[index], known or following))
    return parts


def _pieces(text: str, limit: int) -> Iterator[str]:
    # A control character says nothing, and a NUL would end the text for the C library.
    clean = "".join(" " if unicodedata.category(c) == "Cc" and c != "\n" else c for c in text)
    for sentence in _SENTENCE_END.split(clean):
        rest = " ".join(sentence.split())
        while len(rest) > limit:
            window = rest[: limit + 1]
            cuts = [match.end() for match in _CLAUSE_END.finditer(window)]
            cut = cuts[-1] if cuts else window.rfind(" ")
            if cut <= 0:
                cut = limit
            yield rest[:cut].strip()
            rest = rest[cut:].strip()
        if rest and not _is_decoration(rest):
            yield rest


def _is_decoration(line: str) -> bool:
    """Dots, brackets, rules: nothing one would say. A sign (+, -, ==) is said and stays."""
    rest = [character for character in line if character not in _SILENT_MARKS and character != " "]
    return not rest or (len(rest) >= 3 and len(set(rest)) == 1 and not rest[0].isalnum())


def language_of(text: str) -> str | None:
    """Russian as soon as a fifth of the letters is Cyrillic: his Russian sentences are full of
    names in Latin letters ("Запустил speech-stt в k3s-gpu-cluster"), the reverse hardly happens.
    None without any letter."""
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return None
    cyrillic = sum("\u0400" <= character <= "\u052f" for character in letters)
    return "russian" if cyrillic * 5 >= len(letters) else "english"


class QwenVoice:
    """The loaded model. One reading at a time: the runtime has one context on the card."""

    def __init__(self, runtime: QwenRuntime) -> None:
        self._runtime = runtime
        self._lock = threading.Lock()

    def read(self, text: str, *, voice: str) -> QwenReading:
        parts = split_for_reading(text)
        if not parts:
            raise QwenSynthesisError("there is nothing to read in this text")
        pause = np.zeros(int(PART_PAUSE_SECONDS * QWEN_SAMPLE_RATE), dtype=np.float32)
        sound: list[np.ndarray] = []
        with self._lock:
            for part in parts:
                if sound:
                    sound.append(pause)
                sound.append(self._read_part(part, voice))
        languages = {part.language for part in parts}
        return QwenReading(
            wav=wav_bytes(concat_audio(sound), sample_rate=QWEN_SAMPLE_RATE),
            parts=len(parts),
            language="russian" if "russian" in languages else "english",
        )

    def _read_part(self, part: Part, voice: str) -> np.ndarray:
        seconds = len(part.text) * MAX_SECONDS_PER_CHARACTER + SPARE_SECONDS
        frames = int(seconds * QWEN_FRAMES_PER_SECOND)
        for _ in range(ATTEMPTS):
            # Streamed although nobody listens yet: decoding a whole part at once took up to 1.4 GB
            # more of the card, growing with the part's length; in small pieces it stays the same.
            pieces: list[np.ndarray] = []
            try:
                for audio, sample_rate in self._runtime.stream(
                    text=part.text, lang=part.language, speaker=voice, max_new_tokens=frames
                ):
                    if sample_rate != QWEN_SAMPLE_RATE:
                        raise QwenSynthesisError(f"unexpected sample rate {sample_rate}")
                    pieces.append(np.asarray(audio, dtype=np.float32).reshape(-1))
            except QwenSynthesisError:
                raise
            except RuntimeError:  # the engine's own failures; the next attempt may do
                continue
            sound = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
            ran_away = sound.size >= (frames - 1) / QWEN_FRAMES_PER_SECOND * QWEN_SAMPLE_RATE
            if not ran_away and _is_speech(sound):
                return np.clip(sound, -1.0, 1.0)
        raise QwenSynthesisError(f"no usable sound for one part after {ATTEMPTS} attempts")


def _is_speech(sound: np.ndarray) -> bool:
    if not sound.size or not np.isfinite(sound).all():
        return False
    whole = sound[: sound.size // SOUND_WINDOW * SOUND_WINDOW]
    if not whole.size:
        return False
    # The swing inside a window, not its level: a constant value is no sound.
    swing = np.ptp(whole.reshape(-1, SOUND_WINDOW), axis=1) / 2
    return float((swing >= QUIET_PEAK).mean()) >= MIN_SOUNDING_SHARE


def load_qwen_voice() -> QwenVoice:
    """From the two GGUF files named in the environment; needs ``qwentts-cpp-python`` and CUDA."""
    paths = []
    for name in (ENV_QWEN_TALKER, ENV_QWEN_CODEC):
        path = Path(os.environ.get(name) or "")
        if not path.is_file():
            raise QwenSynthesisError(f"{name} does not name a file")
        paths.append(path)
    try:
        QwenTTS = importlib.import_module("qwentts_cpp").QwenTTS
    except ImportError as exc:
        raise QwenSynthesisError(
            "qwentts-cpp-python is not installed; this engine lives in docker/qwen-tts only"
        ) from exc
    return QwenVoice(QwenTTS(talker_path=paths[0], codec_path=paths[1], log_level="error"))
