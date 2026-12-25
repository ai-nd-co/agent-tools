"""The invented-text filter: what it drops, and the real speech it must keep."""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace as NS

sys.path.insert(0, "/opt/gs-speech")

from gs_speech import nospeech  # noqa: E402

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


def seg(text: str, start: float = 0.0, end: float = 2.0) -> NS:
    return NS(text=text, start=start, end=end, no_speech_prob=0.1)


def info(duration: float, top: float | None) -> NS:
    probs = None if top is None else [("ru", 0.046), ("es", top), ("en", 0.01)]
    return NS(duration=duration, all_language_probs=probs)


def run(texts: list[str], duration: float, top: float | None) -> list[str]:
    return [
        s.text for s in nospeech.drop_invented(iter([seg(t) for t in texts]), info(duration, top))
    ]


class Invented(unittest.TestCase):
    def test_credit_is_dropped_whatever_the_confidence(self) -> None:
        for text in CREDITS:
            for top in (0.2, 0.99, None):
                with self.subTest(text=text, top=top):
                    self.assertEqual(run([text], 2.8, top), [])

    def test_sign_off_is_dropped_only_from_a_short_unsure_clip(self) -> None:
        for text in SIGN_OFFS:
            with self.subTest(text=text):
                self.assertEqual(run([text], 2.8, 0.219), [])
                self.assertEqual(run([text], 2.8, 0.9), [text])
                self.assertEqual(run([text], 2.8, None), [text])
                self.assertEqual(run([text], 12.0, 0.219), [text])

    def test_speech_is_kept_even_when_unsure(self) -> None:
        for text in SPEECH:
            for top in (0.05, 0.99, None):
                with self.subTest(text=text, top=top):
                    self.assertEqual(run([text], 2.8, top), [text])

    def test_a_credit_segment_goes_and_its_neighbours_stay(self) -> None:
        self.assertEqual(run(["Проверь отчёт.", CREDITS[0]], 40.0, 0.98), ["Проверь отчёт."])

    def test_a_confident_other_language_is_not_noise(self) -> None:
        # Uzbek: low for en and ru, high for "uz"/"tr".
        self.assertEqual(run(["you"], 2.0, 0.7), ["you"])

    def test_a_long_clip_stays_lazy(self) -> None:
        pulled = []

        def source():  # noqa: ANN202
            for i in range(3):
                pulled.append(i)
                yield seg(f"part {i}")

        it = nospeech.drop_invented(source(), info(40.0, 0.1))
        self.assertEqual(pulled, [])
        next(it)
        self.assertEqual(pulled, [0])

    def test_the_log_never_carries_the_text(self) -> None:
        with self.assertLogs("gs_speech.nospeech", "INFO") as logs:
            run([CREDITS[0]], 2.8, 0.2)
            run(["тайное слово"], 2.8, 0.2)
        self.assertNotRegex(" ".join(logs.output).lower(), "torzok|тайное")

    def test_the_wrapper_keeps_arguments_and_info(self) -> None:
        i = info(2.8, 0.2)

        def transcribe(self, audio, language=None):  # noqa: ANN001, ANN202
            return iter([seg(CREDITS[0])]), i

        segments, got = nospeech.without_invented(transcribe)(None, "a", language="ru")
        self.assertIs(got, i)
        self.assertEqual(list(segments), [])


if __name__ == "__main__":
    unittest.main()
