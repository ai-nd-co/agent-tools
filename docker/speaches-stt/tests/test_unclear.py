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
    "Субтитры добавил DimaTorzok",
    "Субтитры подогнал «Симон»",
    "Спасибо за субтитры Алексею Дубровскому!",
    "С вами был Игорь Негода.",
    "Редактор субтитров А.Семкин Корректор А.Егорова",
    "Субтитры сделаны сообществом Amara.org",
    "Subtitles by the Amara.org community",
    "Transcription by CastingWords",
]
SIGN_OFFS = [
    "Продолжение следует...",
    "Спасибо за просмотр!",
    "Подписывайтесь на канал!",
    "Субтитры",
    "При поддержке",
    "Thanks for watching!",
]
SPEECH = [
    "Субтитры делал DimaTorzok, вот что он мне опять написал, убери это.",
    "Нужно поставить флаг, который отсеивает субтитры.",
    "Субтитры сделай на русском",
    "Субтитры сделал я.",
    "Субтитры сделал Хуршид.",
    "Субтитры сделал Claude.",
    "Субтитры делал не я",
    "Субтитры сделаны для слабослышащих.",
    "Редактор субтитров не работает.",
    "Редактор субтитров я проверю завтра.",
    "Корректор нужен.",
    "Корректор фар не работает.",
    "Да.",
    "Спасибо.",
    "Спасибо за внимание.",
    "Продолжение следует завтра",
    "При поддержке Хуршида мы это сделали.",
    "Thank you.",
    "Thanks.",
    "Bye.",
    "you",
    "Subtitles by ESA are wrong.",
    "Subtitles by tomorrow, please",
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
        # The top probability counts, whichever language has it, not only en and ru.
        self.assertEqual(run([SIGN_OFFS[0]], 2.0, 0.7), [SIGN_OFFS[0]])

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

    def test_a_credit_sentence_inside_a_segment_is_marked(self) -> None:
        for credit in (
            "Субтитры создавал DimaTorzok.",
            "Редактор субтитров А. Семкин Корректор А. Егорова.",
        ):
            with self.subTest(credit=credit):
                got = run([f" Проверь отчёт. {credit} И ответь ему."], 98.0, 0.98)
                self.assertEqual(got, [f" Проверь отчёт. {unclear.MARK_RU} И ответь ему."])
        got = run(["Посмотри. Субтитры сделал DimaTorzok"], 30.0, 0.98)
        self.assertEqual(got, [f" Посмотри. {unclear.MARK_RU}"])

    def test_untouched_segments_are_the_same_objects(self) -> None:
        s = seg("  Два  пробела. Обычный текст.")
        self.assertIs(next(unclear.mark_invented(iter([s]), info(40.0, 0.98))), s)

    def test_words_match_the_marked_text_and_keep_the_time(self) -> None:
        tokens = ["Да.", "Субтитры", "делал", "DimaTorzok.", "Нет."]
        words = [Word(float(i), i + 1.0, f" {t}") for i, t in enumerate(tokens)]
        s = seg(" " + " ".join(tokens), end=5.0, words=words)
        (got,) = unclear.mark_invented(iter([s]), info(5.0, 0.9))
        self.assertEqual("".join(w.word for w in got.words), got.text)
        self.assertEqual((got.words[0], got.words[-1]), (words[0], words[-1]))
        self.assertEqual((got.words[1].start, got.words[-2].end), (1.0, 4.0))

    def test_words_that_do_not_line_up_are_left_out(self) -> None:
        s = seg(CREDITS[0], words=[Word(0.0, 1.0, " Субтитры")])
        (got,) = unclear.mark_invented(iter([s]), info(5.0, 0.9))
        self.assertEqual(got.words, [])

    def test_a_sign_off_over_several_segments_becomes_one_mark(self) -> None:
        parts = [seg("Спасибо", end=1.0), seg("за просмотр!", start=1.0, end=2.5)]
        (got,) = unclear.mark_invented(iter(parts), info(3.0, 0.2))
        self.assertEqual((got.text, got.start, got.end), (RU, 0.0, 2.5))

    def test_the_real_segment_and_word_classes(self) -> None:
        try:
            from faster_whisper.transcribe import Segment as RealSegment
            from faster_whisper.transcribe import Word as RealWord
        except ImportError:
            self.skipTest("faster-whisper is only in the image")
        real = RealSegment(
            id=1,
            seek=0,
            start=0.0,
            end=2.8,
            text=CREDITS[0],
            tokens=[1],
            avg_logprob=-0.4,
            compression_ratio=1.0,
            no_speech_prob=0.3,
            words=[
                RealWord(float(i), i + 1.0, f" {t}", 0.5) for i, t in enumerate(CREDITS[0].split())
            ],
            temperature=0.0,
        )
        (got,) = unclear.mark_invented(iter([real]), info(2.8, 0.2))
        self.assertIsInstance(got, RealSegment)
        self.assertEqual("".join(w.word for w in got.words), RU)

    def test_no_segments_stay_no_segments(self) -> None:
        self.assertEqual(run([], 2.0, 0.1), [])


if __name__ == "__main__":
    unittest.main()
