"""Drops the text Whisper invents when nobody speaks.

Whisper learned from subtitles, so a breath, a cough or a mumble that passes the speech detector
can come back as a subtitle credit ("Субтитры делал DimaTorzok") or a sign-off ("Продолжение
следует...").
Two rules, both on the WHOLE text of a segment or clip, never on part of it, so real words are kept:

1. A credit (CREDIT) is dropped wherever it is all a segment says. Nobody dictates one on its own.
2. A sign-off (SIGN_OFF) can be real speech, so it is dropped only when it is all a short clip says
   AND Whisper could not tell the language: the best probability over ALL languages is under
   MAX_LANGUAGE_P. That is over all languages, not the allowed set, so Uzbek speech (confidently
   "uz" or "tr", outside en/ru) does not look like noise. With a caller-given language there is no
   such measure, and rule 2 does not apply.

What is left is an ordinary empty transcript, the answer for silence. The log carries numbers and
the rule, never the text. Env: GS_STT_DROP_INVENTED (default on).
"""

from __future__ import annotations

import functools
import logging
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

logger = logging.getLogger("gs_speech.nospeech")

SHORT_CLIP_S = 10.0
MAX_LANGUAGE_P = 0.4

# A name in a credit: one to three words ("DimaTorzok", "А Семкин"). The text is normalised first.
_NAME = r"\w+(?: \w+){0,2}"
CREDIT = re.compile(
    r"(?:"
    r"(?:редактор )?субтитр(?:ы|ов) "
    rf"(?:с?делала?|создавала?|создала?|подготовила?|подогнала?) {_NAME}"
    rf"|редактор субтитров {_NAME}(?: корректор {_NAME})?"
    rf"|корректор {_NAME}"
    r"|субтитры (?:сделаны|созданы|подготовлены|предоставлены) "
    r"(?:сообществом|при поддержке|для) .{1,40}"
    r"|(?:субтитры )?(?:от )?(?:сообщества )?amara org"
    r"|(?:subtitles|subtitled|captions|transcribed|transcription) by (?:the )?"
    r"(?:amara org community|dimatorzok|esa|castingwords)(?: .{1,20})?"
    r")"
)
SIGN_OFF = re.compile(
    r"(?:"
    r"продолжение следует"
    r"|(?:всем )?спасибо за (?:просмотр|внимание|субтитры)"
    r"|(?:подписывайтесь|подпишитесь) на (?:мой |наш |этот )?канал"
    r"|субтитры(?: с?делал)?"
    r"|(?:субтитры )?при поддержке(?: .{1,40})?"
    r"|(?:thank you|thanks)(?: (?:so|very) much)?(?: for watching)?"
    r"|(?:please )?(?:like and )?subscribe(?: to (?:my|our|the) channel)?"
    r"|you|bye(?: bye)?"
    r")"
)


def normalise(text: str) -> str:
    """Lower case, ё as е, and everything but letters and digits as one space."""
    return " ".join(re.findall(r"\w+", text.lower().replace("ё", "е").replace("_", " ")))


def is_credit(text: str) -> bool:
    return CREDIT.fullmatch(normalise(text)) is not None


def is_sign_off(text: str) -> bool:
    return SIGN_OFF.fullmatch(normalise(text)) is not None


def best_language_probability(info) -> float | None:  # noqa: ANN001
    """The top probability over every language; None when the language was given, not detected."""
    probs = getattr(info, "all_language_probs", None)
    return max((float(p) for _, p in probs), default=None) if probs else None


def drop_invented(segments: Iterable, info) -> Iterator:  # noqa: ANN001
    """The segments of one clip without the invented ones. Lazy for a long clip, as before."""
    duration = float(info.duration)
    language_p = best_language_probability(info)
    if duration <= SHORT_CLIP_S and language_p is not None and language_p < MAX_LANGUAGE_P:
        segments = list(segments)
        text = " ".join(s.text for s in segments)
        dropped = is_sign_off(text)
        # Counted even when the text is kept: these numbers are what a better rule would need.
        logger.info(
            "no-speech: unsure clip %s, %.1f s, language %.3f, no-speech %.2f, %d words",
            "dropped" if dropped else "kept",
            duration,
            language_p,
            max((s.no_speech_prob for s in segments), default=0.0),
            len(text.split()),
        )
        if dropped:
            return
    for s in segments:
        if is_credit(s.text):
            logger.info(
                "no-speech: credit dropped, clip %.1f s, segment %.1f-%.1f, language %s",
                duration,
                s.start,
                s.end,
                "given" if language_p is None else f"{language_p:.3f}",
            )
            continue
        yield s


def without_invented(orig: Callable) -> Callable:
    """Wraps BatchedInferencePipeline.transcribe, which returns (segments, info)."""

    @functools.wraps(orig)
    def transcribe(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        segments, info = orig(self, *args, **kwargs)
        return drop_invented(segments, info), info

    return transcribe
