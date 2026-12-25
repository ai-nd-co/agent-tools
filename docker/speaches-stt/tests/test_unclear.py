"""Invented text: what gets the mark, and the real speech that must stay."""

from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from types import SimpleNamespace as NS

sys.path.insert(0, "/opt/gs-speech")

from gs_speech import unclear  # noqa: E402

CREDITS = [
    "Субтитры делал DimaTorzok",
    " Субтитры сделал DimaTorzok.",
    "Субтитры создавал DimaTorzok",
    "Субтитры подогнал «Симон»",
    "Редактор субтитров А.Семкин Корректор А.Егорова",
    "Субтитры сделаны сообществом Amara.org",
    "Subtitles by the Amara.org community",
    "Transcription by CastingWords",
]
SIGN_OFFS = [
    "Продолжение следует...",
    "Спасибо за просмотр!",
    "Всем спасибо за внимание.",
    "Подписывайтесь на канал!",
    "Субтитры",
    "При поддержке Президентских грантов",
    "Thank you.",
    "Thanks for watching!",
    "you",
]
SPEECH = [
    "Субтитры делал DimaTorzok, вот что он мне опять написал, убери это.",
    "Нужно поставить флаг, который отсеивает субтитры.",
    "Субтитры сделай на русском",
    "Сделай субтитры для видео",
    "Субтитры делать не надо",
    "Да.",
    "Спасибо.",
    "Спасибо за помощь",
    "Продолжение следует завтра",
    "При поддержке Хуршида мы это сделали, и теперь надо проверить остальное ещё раз.",
    "Thank you for the report",
    "Subtitles by tomorrow, please",
    "Yes, do it.",
]


@dataclass
class Word:
    start: float
    end: float
    word: str


@dataclass
class Segment:
    text: str
    start: float = 0.0
    end: float = 2.0
    avg_logprob: float = -0.4
    words: list | None = None


def seg(text: str, **kw) -> Segment:  # noqa: ANN003
    return Segment(text, **kw)


def info(duration: float, top: float | None) -> NS:
    probs = None if top is None else [("ru", 0.046), ("es", top), ("en", 0.01)]
    return NS(duration=duration, all_language_probs=probs)


def run(texts: list[str], duration: float, top: float | None) -> list[str]:
    return [
        s.text for s in unclear.mark_invented(iter([seg(t) for t in texts]), info(duration, top))
    ]


RU, EN = f" {unclear.MARK_RU}", f" {unclear.MARK_EN}"


class Invented(unittest.TestCase):
    def test_credit_is_marked_whatever_the_confidence(self) -> None:
        for text in CREDITS:
            for top in (0.2, 0.99, None):
                with self.subTest(text=text, top=top):
                    self.assertIn(run([text], 2.8, top), ([RU], [EN]))

    def test_sign_off_is_marked_only_from_a_short_unsure_clip(self) -> None:
        for text in SIGN_OFFS:
            with self.subTest(text=text):
                self.assertIn(run([text], 2.8, 0.219), ([RU], [EN]))
                self.assertEqual(run([text], 2.8, 0.9), [text])
                self.assertEqual(run([text], 2.8, None), [text])
                self.assertEqual(run([text], 12.0, 0.219), [text])

    def test_speech_is_kept_even_when_unsure(self) -> None:
        for text in SPEECH:
            for top in (0.05, 0.99, None):
                with self.subTest(text=text, top=top):
                    self.assertEqual(run([text], 2.8, top), [text])

    def test_a_credit_segment_is_marked_and_its_neighbours_stay(self) -> None:
        self.assertEqual(run(["Проверь отчёт.", CREDITS[0]], 40.0, 0.98), ["Проверь отчёт.", RU])

    def test_a_confident_other_language_is_not_noise(self) -> None:
        # Uzbek: low for en and ru, high for "uz"/"tr".
        self.assertEqual(run(["you"], 2.0, 0.7), ["you"])

    def test_a_long_clip_stays_lazy(self) -> None:
        pulled = []

        def source():  # noqa: ANN202
            for i in range(3):
                pulled.append(i)
                yield seg(f"part {i}")

        it = unclear.mark_invented(source(), info(40.0, 0.1))
        self.assertEqual(pulled, [])
        next(it)
        self.assertEqual(pulled, [0])

    def test_the_log_never_carries_the_text(self) -> None:
        with self.assertLogs("gs_speech.unclear", "INFO") as logs:
            run([CREDITS[0]], 2.8, 0.2)
            run(["тайное слово"], 2.8, 0.2)
        self.assertNotRegex(" ".join(logs.output).lower(), "torzok|тайное")

    def test_the_wrapper_keeps_arguments_and_info(self) -> None:
        i = info(2.8, 0.2)

        def transcribe(self, audio, language=None):  # noqa: ANN001, ANN202
            return iter([seg(CREDITS[0])]), i

        segments, got = unclear.without_invented(transcribe)(None, "a", language="ru")
        self.assertIs(got, i)
        self.assertEqual([x.text for x in segments], [RU])

    def test_the_mark_follows_the_script_of_the_credit(self) -> None:
        self.assertEqual(run([CREDITS[0]], 2.8, 0.2), [RU])
        self.assertEqual(run(["Transcription by CastingWords"], 2.8, 0.2), [EN])

    def test_words_match_the_marked_text_and_stay_in_the_segment(self) -> None:
        s = seg(CREDITS[0], start=1.0, end=4.0, words=[Word(1.0, 2.0, " Субтитры")])
        (got,) = unclear.mark_invented(iter([s]), info(5.0, 0.2))
        self.assertEqual("".join(w.word for w in got.words), got.text)
        self.assertEqual((got.words[0].start, got.words[-1].end), (1.0, 4.0))

    def test_no_segments_stay_no_segments(self) -> None:
        self.assertEqual(run([], 2.0, 0.1), [])


if __name__ == "__main__":
    unittest.main()
