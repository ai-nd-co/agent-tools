"""Marks the text Whisper invents when it cannot read a clip.

Whisper learned from subtitles, so speech it cannot make out can come back as a subtitle credit
("Субтитры делал DimaTorzok") or a sign-off ("Продолжение следует..."). The clip is NOT silent:
silence is removed before Whisper, and the note this was built on held a real, loud question
(Davron, 2026-12-25). So the invented text is replaced by a visible mark, never by nothing. Decoding again is
no way out: about 20 settings on that note gave either the credit or other invented words.

Two rules, both on the WHOLE text of a segment or clip, never on part of it, so real words stay:

1. A credit (CREDIT) is marked wherever it is all a segment says. Nobody dictates one on its own.
2. A sign-off (SIGN_OFF) can be real speech, so it is marked only when it is all a short clip says
   AND Whisper could not tell the language: the best probability over ALL languages is under
   MAX_LANGUAGE_P. That is over all languages, not the allowed set, so Uzbek speech (confidently
   "uz" or "tr", outside en/ru) does not look unclear. With a caller-given language there is no
   such measure, and rule 2 does not apply.

A transcript with a mark skips the LLM pass (punct.py), which could otherwise make up the missing
words from the chat's context. The log carries numbers, never the text. Env: GS_STT_MARK_INVENTED
(default on).
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

logger = logging.getLogger("gs_speech.unclear")

SHORT_CLIP_S = 10.0
MAX_LANGUAGE_P = 0.4
MARK_RU = "[речь не разобрана]"
MARK_EN = "[speech not understood]"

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


def has_mark(text: str) -> bool:
    return MARK_RU in text or MARK_EN in text


def marked(segment, end: float | None = None):  # noqa: ANN001, ANN201
    """The segment with the mark as its text; its words, if asked for, share its time evenly."""
    mark = MARK_RU if re.search("[а-яё]", segment.text.lower()) else MARK_EN
    start, end = segment.start, segment.end if end is None else end
    words = segment.words
    if words:
        parts = mark.split()
        step = (end - start) / len(parts)
        words = [
            dataclasses.replace(
                words[0], start=start + i * step, end=start + (i + 1) * step, word=f" {part}"
            )
            for i, part in enumerate(parts)
        ]
    return dataclasses.replace(segment, end=end, text=f" {mark}", words=words)


def mark_invented(segments: Iterable, info) -> Iterator:  # noqa: ANN001
    """The segments of one clip, the invented ones marked. Lazy for a long clip, as before."""
    duration = float(info.duration)
    language_p = best_language_probability(info)
    if duration <= SHORT_CLIP_S and language_p is not None and language_p < MAX_LANGUAGE_P:
        segments = list(segments)
        text = " ".join(s.text for s in segments)
        sign_off = is_sign_off(text)
        # Logged even when the text is kept: these numbers are what a better rule would need.
        logger.info(
            "unclear: unsure clip %s, %.1f s, language %.3f, logprob %.2f, %d words",
            "marked" if sign_off else "not a sign-off",
            duration,
            language_p,
            min((s.avg_logprob for s in segments), default=0.0),
            len(text.split()),
        )
        if sign_off:
            yield marked(segments[0], end=segments[-1].end)
            return
    for s in segments:
        if is_credit(s.text):
            logger.info(
                "unclear: credit marked, clip %.1f s, segment %.1f-%.1f, language %s",
                duration,
                s.start,
                s.end,
                "given" if language_p is None else f"{language_p:.3f}",
            )
            s = marked(s)  # noqa: PLW2901
        yield s


def without_invented(orig: Callable) -> Callable:
    """Wraps BatchedInferencePipeline.transcribe, which returns (segments, info)."""

    @functools.wraps(orig)
    def transcribe(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        segments, info = orig(self, *args, **kwargs)
        return mark_invented(segments, info), info

    return transcribe
