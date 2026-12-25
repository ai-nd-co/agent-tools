"""Marks the text Whisper invents when it cannot read a clip.

Whisper learned from subtitles, so speech it cannot make out can come back as a subtitle credit
("Субтитры делал DimaTorzok") or a sign-off ("Продолжение следует..."). Such a clip is not silent:
silence is removed before Whisper, and the note this was built on held a real, loud question
(Davron, 2026-12-25). So the invented text is replaced by a visible mark, never by nothing.
Decoding again is no way out: about 20 settings on that note gave either the credit or other
invented words.

Two rules, both on whole sentences, never on part of one, so real words stay:

1. A credit with a name Whisper is known to have learned (CREDIT, EDITOR) is marked wherever it is
   a whole sentence: in long notes with pauses it also turns up between real sentences.
2. A sign-off (SIGN_OFF) can be real speech, so it is marked only when it is all a short clip says
   AND Whisper could not tell the language: the best probability over ALL languages, not only the
   allowed ones, is under MAX_LANGUAGE_P. With a caller-given language there is no such measure,
   and rule 2 does not apply.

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
# Where one sentence ends and the next begins; how many such pieces one credit may span.
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
MAX_JOIN = 4
MARK_RU = "[речь не разобрана]"
MARK_EN = "[speech not understood]"

# Only names Whisper is known to have learned: "Субтитры сделал <any name>" can be a real sentence.
# All patterns but EDITOR match the normalised text.
_WHO = r"(?:dima ?torzok|симон|алексе(?:й|ю) дубровск(?:ий|ому)|игорь негода)"
CREDIT = re.compile(
    r"(?:"
    rf"субтитры (?:(?:с?делал|создавал|создал|подготовил|подогнал|предоставил|добавил|от) )?{_WHO}"
    rf"|спасибо за субтитры {_WHO}"
    r"|с вами был игорь негода"
    r"|(?:субтитры (?:сделаны|созданы|предоставлены) )?сообществ(?:о|ом) amara org"
    r"|субтитры amara org"
    r"|(?:subtitles|captions) by the amara org community"
    r"|(?:transcribed|transcription) by (?:castingwords|https otter ai)"
    r")"
)
# "Редактор субтитров А.Семкин Корректор А.Егорова": initial and surname, in the original case.
_INITIAL = r"[А-ЯЁ]\.\s?[А-ЯЁ][а-яё]+"
EDITOR = re.compile(rf"\s*Редактор субтитров {_INITIAL}[.,]?(?:\s+Корректор {_INITIAL}[.,]?)?\s*")
# Phrases hardly anyone sends as a whole voice note. Everyday ones ("Thank you", "Bye") are left
# out on purpose: short real notes are often unsure too.
SIGN_OFF = re.compile(
    r"(?:"
    r"продолжение следует"
    r"|(?:всем )?спасибо за просмотр"
    r"|(?:ставьте лайки и )?(?:подписывайтесь|подпишитесь) на (?:мой |наш |этот )?канал"
    r"|субтитры(?: с?делал)?"
    r"|(?:субтитры )?при поддержке"
    r"|(?:thank you|thanks)(?: (?:so|very) much)? for watching"
    r"|(?:please )?(?:like and )?subscribe(?: to (?:my|our|the) channel)?"
    r")"
)


def normalise(text: str) -> str:
    """Lower case, ё as е, and everything but letters and digits as one space."""
    return " ".join(re.findall(r"\w+", text.lower().replace("ё", "е").replace("_", " ")))


def is_credit(text: str) -> bool:
    return bool(CREDIT.fullmatch(normalise(text)) or EDITOR.fullmatch(text))


def is_sign_off(text: str) -> bool:
    return SIGN_OFF.fullmatch(normalise(text)) is not None


def best_language_probability(info) -> float | None:  # noqa: ANN001
    """The top probability over every language; None when the language was given, not detected."""
    probs = getattr(info, "all_language_probs", None)
    return max((float(p) for _, p in probs), default=None) if probs else None


def has_mark(text: str) -> bool:
    return MARK_RU in text or MARK_EN in text


def _mark_for(text: str) -> str:
    return MARK_RU if re.search("[а-яё]", text.lower()) else MARK_EN


def _credit_spans(text: str) -> list[tuple[int, int]]:
    """Token ranges of the credits that are whole sentences of the text ("А. Семкин" ends no
    sentence, so up to MAX_JOIN pieces are tried as one, longest first)."""
    ends, start, count = [], 0, 0
    for piece in SENTENCE_END.split(text.strip()):
        count = start + len(piece.split())
        ends.append((start, count))
        start = count
    tokens, spans, i = text.split(), [], 0
    while i < len(ends):
        for j in range(min(i + MAX_JOIN, len(ends)), i, -1):
            a, b = ends[i][0], ends[j - 1][1]
            if is_credit(" ".join(tokens[a:b])):
                spans.append((a, b))
                i = j
                break
        else:
            i += 1
    return spans


def _with_marks(segment, spans: list[tuple[int, int]]):  # noqa: ANN001, ANN202
    """The segment with each token range replaced by the mark, in its text and in its words. The
    mark's words share the time of what they replace; words that do not line up one to one with the
    text are left out rather than left wrong."""
    tokens = segment.text.split()
    words = segment.words
    aligned = bool(words) and [w.word.strip() for w in words] == tokens
    out_tokens, out_words, at = [], [], 0
    for a, b in [*spans, (len(tokens), len(tokens))]:
        out_tokens += tokens[at:a]
        if aligned:
            out_words += words[at:a]
        at = b
        if a == b:
            continue
        parts = _mark_for(" ".join(tokens[a:b])).split()
        out_tokens += parts
        if aligned:
            start, step = words[a].start, (words[b - 1].end - words[a].start) / len(parts)
            out_words += [
                dataclasses.replace(
                    words[a], start=start + k * step, end=start + (k + 1) * step, word=f" {part}"
                )
                for k, part in enumerate(parts)
            ]
    text = " " + " ".join(out_tokens)
    return dataclasses.replace(segment, text=text, words=out_words if words else words)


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
            words = [w for s in segments for w in s.words or []] or segments[0].words
            whole = dataclasses.replace(segments[0], end=segments[-1].end, text=text, words=words)
            yield _with_marks(whole, [(0, len(text.split()))])
            return
    for s in segments:
        spans = _credit_spans(s.text)
        if spans:
            logger.info(
                "unclear: credit marked, clip %.1f s, segment %.1f-%.1f, %d of %d words,"
                " language %s",
                duration,
                s.start,
                s.end,
                sum(b - a for a, b in spans),
                len(s.text.split()),
                "given" if language_p is None else f"{language_p:.3f}",
            )
            s = _with_marks(s, spans)  # noqa: PLW2901
        yield s


def without_invented(orig: Callable) -> Callable:
    """Wraps BatchedInferencePipeline.transcribe, which returns (segments, info)."""

    @functools.wraps(orig)
    def transcribe(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        segments, info = orig(self, *args, **kwargs)
        return mark_invented(segments, info), info

    return transcribe
