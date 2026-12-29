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
# Good readings are sound for well over half of their tenths of a second, pauses included.
MIN_SOUNDING_SHARE = 0.4

ENV_QWEN_TALKER = "AGENT_TOOLS_QWEN_TALKER"
ENV_QWEN_CODEC = "AGENT_TOOLS_QWEN_CODEC"

_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n+")
_CLAUSE_END = re.compile(r"(?<=[,;:—–])\s+")


class QwenSynthesisError(RuntimeError):
    pass


class QwenRuntime(Protocol):
    """What is used of ``qwentts_cpp.QwenTTS``; tests stand in for it."""

    def synthesize(self, **options: Any) -> tuple[np.ndarray, int]: ...


@dataclass(frozen=True)
class QwenReading:
    wav: bytes
    parts: int
    language: str


def split_for_reading(text: str, *, limit: int = MAX_PART_CHARACTERS) -> list[str]:
    """Whole sentences, joined up to ``limit``; a longer one is cut at a clause, then at a space.

    A change of alphabet starts a new part, so that each part can be read in its own language.
    """
    parts: list[str] = []
    for sentence in _pieces(text, limit):
        joined = f"{parts[-1]} {sentence}" if parts else sentence
        if parts and len(joined) <= limit and language_of(parts[-1]) == language_of(sentence):
            parts[-1] = joined
        else:
            parts.append(sentence)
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
    """Dots, dashes, rules: a line of punctuation alone or of one repeated sign. A lone + or € is
    said, so it stays."""
    if any(character.isalnum() for character in line):
        return False
    if all(unicodedata.category(character)[0] in "PZ" for character in line):
        return True
    return len(line) >= 3 and len(set(line.replace(" ", ""))) == 1


def language_of(text: str) -> str:
    """Russian as soon as a fifth of the letters is Cyrillic: his Russian sentences are full of
    names in Latin letters ("Запустил speech-stt в k3s-gpu-cluster"), the reverse hardly happens."""
    letters = [character for character in text if character.isalpha()]
    cyrillic = sum("\u0400" <= character <= "\u052f" for character in letters)
    return "russian" if letters and cyrillic * 5 >= len(letters) else "english"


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
        languages = {language_of(part) for part in parts}
        return QwenReading(
            wav=wav_bytes(concat_audio(sound), sample_rate=QWEN_SAMPLE_RATE),
            parts=len(parts),
            language="russian" if "russian" in languages else "english",
        )

    def _read_part(self, part: str, voice: str) -> np.ndarray:
        seconds = len(part) * MAX_SECONDS_PER_CHARACTER + SPARE_SECONDS
        frames = int(seconds * QWEN_FRAMES_PER_SECOND)
        for _ in range(ATTEMPTS):
            audio, sample_rate = self._runtime.synthesize(
                text=part, lang=language_of(part), speaker=voice, max_new_tokens=frames
            )
            if sample_rate != QWEN_SAMPLE_RATE:
                raise QwenSynthesisError(f"unexpected sample rate {sample_rate}")
            sound = np.asarray(audio, dtype=np.float32).reshape(-1)
            ran_away = sound.size >= (frames - 1) / QWEN_FRAMES_PER_SECOND * QWEN_SAMPLE_RATE
            if not ran_away and _is_speech(sound):
                return np.clip(sound, -1.0, 1.0)
        raise QwenSynthesisError(f"no usable sound for one part after {ATTEMPTS} attempts")


def _is_speech(sound: np.ndarray) -> bool:
    if not sound.size or not np.isfinite(sound).all():
        return False
    window = min(sound.size, QWEN_SAMPLE_RATE // 10)
    peaks = np.abs(sound[: sound.size // window * window]).reshape(-1, window).max(axis=1)
    return float((peaks >= QUIET_PEAK).mean()) >= MIN_SOUNDING_SHARE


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
