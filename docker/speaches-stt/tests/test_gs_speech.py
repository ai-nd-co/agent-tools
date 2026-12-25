"""Unit tests for gs_speech. No GPU: Whisper is a stand-in. Run inside the image:

docker run --rm --entrypoint python <image> -I -m unittest discover -s /opt/gs-speech/tests -v
"""

from __future__ import annotations

import asyncio
import io
import sys
import threading
import time
import unittest
import wave
from contextlib import contextmanager

sys.path.insert(0, "/opt/gs-speech")

import numpy as np  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from gs_speech import ext, langid  # noqa: E402
from gs_speech.serve import PortRouter  # noqa: E402


def wav_bytes(seconds: float = 1.0) -> bytes:
    t = np.arange(int(16000 * seconds)) / 16000
    pcm = (0.2 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm)
    return buf.getvalue()


class FakeWhisper:
    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.calls = 0

    def detect_language(self, audio):  # noqa: ANN001, ANN201
        self.calls += 1
        assert audio.dtype == np.float32 and audio.ndim == 1
        time.sleep(self.delay)
        return "ru", 0.9, [("ru", 0.9), ("en", 0.07), ("uz", 0.03)]


class FakeModel:
    model_id = "Systran/faster-whisper-large-v3"
    compute_type = "int8"
    revision = "edaa852"

    def __init__(self, whisper: FakeWhisper | None) -> None:
        self.whisper = whisper

    @contextmanager
    def use(self):  # noqa: ANN201
        yield self.whisper


class AllowlistTest(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertIsNone(ext.parse_allowlist(None))
        self.assertIsNone(ext.parse_allowlist("  "))
        got = ext.parse_allowlist("a/b, c/d\ne")
        self.assertEqual(got, frozenset({"a/b", "c/d", "e", "silero_vad_v5"}))

    def test_refuse(self) -> None:
        allow = ext.parse_allowlist("Systran/faster-whisper-large-v3")
        ext.refuse_unless_allowed(allow, "Systran/faster-whisper-large-v3")
        ext.refuse_unless_allowed(allow, "silero_vad_v5")
        ext.refuse_unless_allowed(None, "anything/at-all")
        with self.assertRaises(HTTPException) as cm:
            ext.refuse_unless_allowed(allow, "Systran/faster-whisper-tiny")
        self.assertEqual(cm.exception.status_code, 403)


class LanguageSetTest(unittest.TestCase):
    PROBS = [("lv", 0.321), ("en", 0.264), ("lt", 0.208), ("ru", 0.022)]

    def test_parse(self) -> None:
        self.assertIsNone(ext.parse_language_set(""))
        self.assertEqual(ext.parse_language_set("EN, ru"), frozenset({"en", "ru"}))

    def test_pick(self) -> None:
        d = ("lv", 0.321, self.PROBS)
        self.assertEqual(ext.pick_language(d, frozenset({"en", "ru"}))[:2], ("en", 0.264))
        self.assertIs(ext.pick_language(d, None), d)
        self.assertIs(ext.pick_language(d, frozenset({"lv", "en"})), d)  # detected one is allowed
        self.assertIs(ext.pick_language(d, frozenset({"uz"})), d)  # nothing allowed among the probs

    def test_only_inside_a_transcription(self) -> None:
        seen = []

        def handler() -> None:
            seen.append(getattr(ext._restrict, "langs", None))  # noqa: SLF001

        handler()
        ext.with_languages(handler, frozenset({"en"}))()
        handler()
        self.assertEqual(seen, [None, frozenset({"en"}), None])

    def test_generator_per_item_and_close(self) -> None:
        seen, closed = [], []

        def gen():  # noqa: ANN202
            try:
                for _ in range(3):
                    seen.append(getattr(ext._restrict, "langs", None))  # noqa: SLF001
                    yield 1
            finally:
                closed.append(True)

        g = ext.with_languages_generator(gen, frozenset({"ru"}))()
        next(g)
        self.assertIsNone(getattr(ext._restrict, "langs", None))  # noqa: SLF001 - not leaked between items
        next(g)
        g.close()
        self.assertEqual(seen, [frozenset({"ru"})] * 2)
        self.assertEqual(closed, [True])


class BatchSizeTest(unittest.TestCase):
    def test_default_only(self) -> None:
        seen = []

        def transcribe(self, audio, language=None, batch_size=8):  # noqa: ANN001, ANN202 - faster-whisper's shape
            seen.append(batch_size)

        wrapped = ext.with_batch_size(transcribe, 2)
        wrapped(None, "a")
        wrapped(None, "a", batch_size=8)
        wrapped(None, "a", None, 4)  # positional
        self.assertEqual(seen, [2, 8, 4])

    def test_real_signature(self) -> None:
        from faster_whisper import BatchedInferencePipeline

        self.assertIn(
            "batch_size",
            __import__("inspect").signature(BatchedInferencePipeline.transcribe).parameters,
        )


class BatchedFallbackTest(unittest.TestCase):
    """Per-chunk fallback wrapper for BatchedInferencePipeline.generate_segment_batched."""

    @staticmethod
    def _options(**overrides):  # noqa: ANN003, ANN205
        from dataclasses import dataclass

        @dataclass
        class Opts:
            beam_size: int = 5
            best_of: int = 5
            patience: float = 1.0
            length_penalty: float = 1.0
            repetition_penalty: float = 1.0
            no_repeat_ngram_size: int = 0
            log_prob_threshold: float | None = -1.0
            no_speech_threshold: float | None = 0.6
            compression_ratio_threshold: float | None = 2.4
            condition_on_previous_text: bool = False
            prompt_reset_on_temperature: float = 0.5
            temperatures: list[float] = None  # type: ignore[assignment]
            initial_prompt: str | list[int] | None = None
            prefix: str | None = None
            suppress_blank: bool = True
            suppress_tokens: list[int] | None = None
            without_timestamps: bool = True
            max_initial_timestamp: float = 0.0
            word_timestamps: bool = False
            prepend_punctuations: str = ""
            append_punctuations: str = ""
            multilingual: bool = False
            max_new_tokens: int | None = None
            clip_timestamps: object = None
            hallucination_silence_threshold: float | None = None
            hotwords: str | None = None

        opts = Opts(temperatures=[0.0])
        for k, v in overrides.items():
            setattr(opts, k, v)
        return opts

    @staticmethod
    def _tokenizer(vocab: dict[int, str]):  # noqa: ANN205
        class _InnerTok:
            def token_to_id(self, s: str) -> int:
                return {"<|ru|>": 900, "<|en|>": 901, "<|lv|>": 902}.get(s, 999)

        class _Tok:
            language = 50259
            sot_sequence = (50258, 50259, 50359)
            tokenizer = _InnerTok()

            def decode(self, tokens: list[int]) -> str:
                return "".join(vocab.get(t, f"w{t} ") for t in tokens)

            def encode(self, text: str) -> list[int]:
                return [100 + i for i, _ in enumerate(text.split())]

        return _Tok()

    @staticmethod
    def _result(tokens: list[int], no_speech_prob: float = 0.05):  # noqa: ANN205
        return type("Res", (), {"sequences_ids": [tokens], "no_speech_prob": no_speech_prob})()

    def _pipeline(
        self,
        fallback_answers: list[tuple[list[int], float, float, float] | Exception],
        *,
        encode_error: Exception | None = None,
        detect_probs: list[tuple[str, float]] | None = None,
    ):  # noqa: ANN201
        calls: list[dict] = []
        encoded: list[int] = []
        answers = list(fallback_answers)
        probs = detect_probs or [("<|ru|>", 0.99)]

        class _InnerModel:
            def detect_language(self, _enc):  # noqa: ANN001, ANN202
                return [probs]

        class _Model:
            max_length = 448
            model = _InnerModel()

            def get_prompt(
                self,
                tokenizer,  # noqa: ANN001
                previous_tokens,  # noqa: ANN001
                without_timestamps: bool = False,
                prefix: str | None = None,
                hotwords: str | None = None,
            ) -> list[int]:
                # Match WhisperModel.get_prompt ordering: previous_tokens precede sot_sequence.
                out = list(previous_tokens) + [50258, 50259, 50359]
                if without_timestamps:
                    out.append(50363)
                return out

            def encode(self, feat):  # noqa: ANN001, ANN202
                if encode_error is not None:
                    raise encode_error
                encoded.append(int(feat[0, 0]))
                return ("enc", int(feat[0, 0]))

            def generate_with_fallback(self, enc, prompt, tokenizer, options):  # noqa: ANN001, ANN202
                calls.append(
                    {
                        "enc": enc,
                        "prompt": list(prompt),
                        "temperatures": list(options.temperatures),
                        "repetition_penalty": options.repetition_penalty,
                        "no_repeat_ngram_size": options.no_repeat_ngram_size,
                    }
                )
                nxt = answers.pop(0)
                if isinstance(nxt, Exception):
                    raise nxt
                toks, lp, nsp, cr = nxt
                return BatchedFallbackTest._result(toks, nsp), lp, options.temperatures[0], cr

        pipe = type("Pipe", (), {"model": _Model()})()
        return pipe, calls, encoded

    def test_clean_batch_has_zero_fallback_calls(self) -> None:
        pipe, calls, encoded = self._pipeline([])
        vocab = {1: "The quick brown fox jumps over the lazy dog."}
        features = np.zeros((2, 80, 10), dtype=np.float32)
        orig_out = [
            {"avg_logprob": -0.15, "no_speech_prob": 0.01, "tokens": [1]},
            {"avg_logprob": -0.20, "no_speech_prob": 0.02, "tokens": [1]},
        ]
        wrapped = ext.with_batched_fallback(lambda self, f, t, o: ("batch_enc", list(orig_out)))
        enc, out = wrapped(pipe, features, self._tokenizer(vocab), self._options())
        self.assertEqual(enc, "batch_enc")
        self.assertEqual(out, orig_out)
        self.assertEqual(calls, [])
        self.assertEqual(encoded, [])

    def test_repetition_loop_is_retried_and_recovered(self) -> None:
        clean_text = "предпред создавать позицию и проверять логику между сменами"
        vocab = {1: "Normal sentence here.", 2: "пред", 3: clean_text}
        clean_cr = ext.compression_ratio(clean_text)
        pipe, calls, encoded = self._pipeline([([3], -0.25, 0.02, clean_cr)])
        features = np.zeros((2, 80, 10), dtype=np.float32)
        features[0, 0, 0] = 10.0
        features[1, 0, 0] = 20.0
        orig_out = [
            {"avg_logprob": -0.18, "no_speech_prob": 0.01, "tokens": [1]},
            {"avg_logprob": -0.12, "no_speech_prob": 0.01, "tokens": [2] * 444},
        ]
        wrapped = ext.with_batched_fallback(lambda self, f, t, o: ("batch_enc", list(orig_out)))
        with self.assertLogs("gs_speech", level="WARNING") as logs:
            enc, out = wrapped(pipe, features, self._tokenizer(vocab), self._options())
        self.assertEqual(enc, "batch_enc")
        self.assertEqual(encoded, [20])  # only chunk 2 re-encoded
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["temperatures"], [0.2, 0.4, 0.6, 0.8, 1.0])
        self.assertEqual(out[0], orig_out[0])
        self.assertEqual(out[1]["tokens"], [3])  # recovered even though lp -0.25 < looped -0.12
        self.assertAlmostEqual(out[1]["avg_logprob"], -0.25)
        self.assertNotIn("пред", "\n".join(logs.output))  # privacy: no transcript text in logs
        self.assertIn("cr+cap -> temp", "\n".join(logs.output))

    def test_last_resort_penalized_pass_runs_when_temp_fallback_still_loops(self) -> None:
        clean_text = "Recovered clean speech after repetition penalty kicked in."
        vocab = {2: "пред", 3: clean_text}
        loop_cr = ext.compression_ratio("пред" * 109)
        clean_cr = ext.compression_ratio(clean_text)
        pipe, calls, _ = self._pipeline(
            [
                ([2] * 109, -0.15, 0.01, loop_cr),  # temp fallback still looped
                ([3], -0.35, 0.02, clean_cr),  # penalized pass broke the loop
            ]
        )
        features = np.ones((1, 80, 10), dtype=np.float32)
        orig_out = [{"avg_logprob": -0.10, "no_speech_prob": 0.01, "tokens": [2] * 109}]
        wrapped = ext.with_batched_fallback(lambda self, f, t, o: ("batch_enc", list(orig_out)))
        with self.assertLogs("gs_speech", level="WARNING") as logs:
            _, out = wrapped(pipe, features, self._tokenizer(vocab), self._options())
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["temperatures"], [0.0, 0.2, 0.4, 0.6])
        self.assertEqual(calls[1]["repetition_penalty"], 1.1)
        self.assertEqual(calls[1]["no_repeat_ngram_size"], 5)
        self.assertEqual(out[0]["tokens"], [3])
        self.assertIn("cr -> penalized", "\n".join(logs.output))

    def test_token_cap_triggers_even_with_normal_compression_ratio(self) -> None:
        # 440 high-entropy tokens -> CR <= 2.4, so only the 448-4=444 cap triggers fallback.
        import hashlib

        vocab = {i: hashlib.sha256(str(i).encode()).hexdigest()[:12] + " " for i in range(1, 450)}
        vocab[999] = "Short complete chunk decoded cleanly."
        clean_cr = ext.compression_ratio(vocab[999])
        pipe, calls, _ = self._pipeline([([999], -0.22, 0.01, clean_cr)])
        features = np.ones((1, 80, 10), dtype=np.float32)
        orig_out = [
            {"avg_logprob": -0.20, "no_speech_prob": 0.01, "tokens": list(range(1, 441))}
        ]
        wrapped = ext.with_batched_fallback(lambda self, f, t, o: ("batch_enc", list(orig_out)))
        with self.assertLogs("gs_speech", level="WARNING") as logs:
            _, out = wrapped(pipe, features, self._tokenizer(vocab), self._options())
        self.assertEqual(len(calls), 1)
        self.assertEqual(out[0]["tokens"], [999])
        self.assertIn("(cap -> temp;", "\n".join(logs.output))

    def test_low_logprob_skips_silence_but_retries_speech_and_keeps_better_original(self) -> None:
        vocab = {1: "Quiet background noise.", 2: "Garbled audio."}
        pipe, calls, _ = self._pipeline([([2], -1.40, 0.10, 1.3)])
        features = np.ones((2, 80, 10), dtype=np.float32)
        orig_out = [
            {"avg_logprob": -1.30, "no_speech_prob": 0.85, "tokens": [1]},  # silence -> skip
            {"avg_logprob": -1.15, "no_speech_prob": 0.10, "tokens": [1]},  # speech -> retry
        ]
        wrapped = ext.with_batched_fallback(lambda self, f, t, o: ("batch_enc", list(orig_out)))
        _, out = wrapped(pipe, features, self._tokenizer(vocab), self._options())
        self.assertEqual(len(calls), 1)  # only chunk 2 retried
        self.assertEqual(out[0], orig_out[0])
        self.assertEqual(out[1]["tokens"], [1])  # original -1.15 beat worse fallback -1.40

    def test_multilingual_and_nonzero_temperature_and_parse_bool(self) -> None:
        self.assertTrue(ext.parse_bool(None, default=True))
        self.assertTrue(ext.parse_bool("1", default=False))
        self.assertFalse(ext.parse_bool("0", default=True))
        with self.assertRaises(ValueError):
            ext.parse_bool("maybe")

        vocab = {2: "пред", 3: "clean output"}
        pipe, calls, _ = self._pipeline(
            [([3], -0.2, 0.01, 1.2)],
            detect_probs=[("<|lv|>", 0.6), ("<|en|>", 0.3), ("<|ru|>", 0.1)],
        )
        features = np.ones((1, 80, 10), dtype=np.float32)
        orig_out = [{"avg_logprob": -0.1, "no_speech_prob": 0.01, "tokens": [2] * 100}]
        wrapped = ext.with_batched_fallback(lambda self, f, t, o: ("batch_enc", list(orig_out)))
        # Token-list initial_prompt containing 50259 before sot_sequence must not be overwritten.
        opts = self._options(
            temperatures=[0.4], multilingual=True, initial_prompt=[50259, 100]
        )
        with ext.restricted_languages(frozenset({"en", "ru"})):
            _, out = wrapped(pipe, features, self._tokenizer(vocab), opts)
        self.assertEqual(calls[0]["temperatures"], [0.6, 0.8, 1.0])
        self.assertEqual(calls[0]["prompt"][0], 50259)  # initial_prompt token preserved
        self.assertEqual(calls[0]["prompt"][3], 901)  # restricted to en (901), not lv (902)
        self.assertEqual(out[0]["tokens"], [3])

    def test_blank_and_timestamp_only_retries_never_erase_speech(self) -> None:
        # Codex P1 regression: blank/whitespace retry (cr=0.0) must not beat truncated speech.
        import hashlib

        vocab = {i: hashlib.sha256(str(i).encode()).hexdigest()[:12] + " " for i in range(1, 450)}
        vocab[50364] = ""  # timestamp-only token decodes to blank
        vocab[999] = "Recovered real speech."
        # Case 1: temp returns empty [], penalized recovers speech -> penalized wins.
        pipe, calls, _ = self._pipeline(
            [
                ([], -1.50, 0.05, 0.0),
                ([999], -0.30, 0.02, ext.compression_ratio(vocab[999])),
            ]
        )
        features = np.ones((1, 80, 10), dtype=np.float32)
        orig_toks = list(range(1, 441))
        orig_out = [{"avg_logprob": -0.20, "no_speech_prob": 0.01, "tokens": orig_toks}]
        wrapped = ext.with_batched_fallback(lambda self, f, t, o: ("batch_enc", list(orig_out)))
        _, out = wrapped(pipe, features, self._tokenizer(vocab), self._options())
        self.assertEqual(len(calls), 2)
        self.assertEqual(out[0]["tokens"], [999])

        # Case 2: both temp (empty) and penalized (timestamp-only) return blank -> keep original.
        pipe2, calls2, _ = self._pipeline(
            [
                ([], -0.10, 0.01, 0.0),
                ([50364, 50364], -0.10, 0.01, 0.0),
            ]
        )
        _, out2 = wrapped(pipe2, features, self._tokenizer(vocab), self._options())
        self.assertEqual(len(calls2), 2)
        self.assertEqual(out2[0]["tokens"], orig_toks)

        # Case 3 (Codex r2 P1): punctuation-only ("...") and silence-like (low lp + high nsp)
        # retries must trigger penalized recovery and never erase original speech.
        vocab[500] = "..."
        vocab[501] = "quiet ghost"
        pipe3, calls3, _ = self._pipeline(
            [
                ([500], -1.50, 0.85, ext.compression_ratio("...")),
                ([501], -1.50, 0.85, ext.compression_ratio("quiet ghost")),
            ]
        )
        _, out3 = wrapped(pipe3, features, self._tokenizer(vocab), self._options())
        self.assertEqual(len(calls3), 2)
        self.assertEqual(out3[0]["tokens"], orig_toks)

        # Case 4: punctuation-only temp retry followed by penalized speech -> penalized wins.
        pipe4, calls4, _ = self._pipeline(
            [
                ([500], -0.10, 0.01, ext.compression_ratio("...")),
                ([999], -0.30, 0.02, ext.compression_ratio(vocab[999])),
            ]
        )
        _, out4 = wrapped(pipe4, features, self._tokenizer(vocab), self._options())
        self.assertEqual(len(calls4), 2)
        self.assertEqual(out4[0]["tokens"], [999])

        # Case 5 (Codex r3 P2): unusable silence-like retry must not inject words into a
        # non-speech original (repetitive punctuation exceeding CR threshold).
        orig_punct = [{"avg_logprob": -1.70, "no_speech_prob": 0.85, "tokens": [500] * 100}]
        wrapped_punct = ext.with_batched_fallback(
            lambda self, f, t, o: ("batch_enc", list(orig_punct))
        )
        pipe5, calls5, _ = self._pipeline(
            [([501], -1.50, 0.85, ext.compression_ratio("quiet ghost"))]
        )
        _, out5 = wrapped_punct(pipe5, features, self._tokenizer(vocab), self._options())
        self.assertEqual(len(calls5), 1)
        self.assertEqual(out5[0]["tokens"], [500] * 100)

    def test_retry_exceptions_are_isolated_per_chunk(self) -> None:
        # Codex P2 regression: failure in encode/temp/penalized must not abort clean chunks.
        vocab = {1: "Clean first chunk.", 2: "пред", 3: "Recovered after temp error.", 4: "пред!"}
        features = np.zeros((2, 80, 10), dtype=np.float32)
        orig_out = [
            {"avg_logprob": -0.15, "no_speech_prob": 0.01, "tokens": [1]},
            {"avg_logprob": -0.10, "no_speech_prob": 0.01, "tokens": [2] * 109},
        ]
        wrapped = ext.with_batched_fallback(lambda self, f, t, o: ("batch_enc", list(orig_out)))

        # Encode failure keeps original chunk 2 and untouched chunk 1.
        pipe_enc, _, _ = self._pipeline([], encode_error=RuntimeError("encode boom"))
        with self.assertLogs("gs_speech", level="WARNING") as logs:
            _, out = wrapped(pipe_enc, features, self._tokenizer(vocab), self._options())
        self.assertEqual(out, orig_out)
        self.assertIn("encode/prompt failed (RuntimeError)", "\n".join(logs.output))
        self.assertNotIn("пред", "\n".join(logs.output))

        # Temp failure still runs penalized recovery; penalized success wins.
        pipe_t, calls_t, _ = self._pipeline(
            [
                RuntimeError("temp boom"),
                ([3], -0.25, 0.02, ext.compression_ratio(vocab[3])),
            ]
        )
        _, out_t = wrapped(pipe_t, features, self._tokenizer(vocab), self._options())
        self.assertEqual(len(calls_t), 2)
        self.assertEqual(out_t[0], orig_out[0])
        self.assertEqual(out_t[1]["tokens"], [3])

        # Penalized failure keeps the better prior candidate (distinguishable tokens + metadata).
        temp_toks = [4] * 10  # lower CR than [2]*109, still >2.4 so penalized runs
        pipe_p, calls_p, _ = self._pipeline(
            [
                (temp_toks, -0.22, 0.03, 3.0),
                RuntimeError("pen boom"),
            ]
        )
        _, out_p = wrapped(pipe_p, features, self._tokenizer(vocab), self._options())
        self.assertEqual(len(calls_p), 2)
        self.assertEqual(out_p[0], orig_out[0])
        self.assertEqual(out_p[1]["tokens"], temp_toks)
        self.assertAlmostEqual(out_p[1]["avg_logprob"], -0.22)
        self.assertAlmostEqual(out_p[1]["no_speech_prob"], 0.03)

    def test_resource_error_stops_penalized_and_remaining_batch_retries(self) -> None:
        # Codex r2 P2 regression: OOM/CUDA errors must not trigger penalized or further GPU work.
        vocab = {2: "пред"}
        features = np.zeros((2, 80, 10), dtype=np.float32)
        orig_out = [
            {"avg_logprob": -0.10, "no_speech_prob": 0.01, "tokens": [2] * 109},
            {"avg_logprob": -0.10, "no_speech_prob": 0.01, "tokens": [2] * 109},
        ]
        wrapped = ext.with_batched_fallback(lambda self, f, t, o: ("batch_enc", list(orig_out)))

        for err in (MemoryError(), RuntimeError("CUDA failed with error out of memory")):
            pipe, calls, encoded = self._pipeline([err])
            with self.assertLogs("gs_speech", level="WARNING") as logs:
                _, out = wrapped(pipe, features, self._tokenizer(vocab), self._options())
            self.assertEqual(len(calls), 1)  # no penalized retry, and chunk 2 not attempted
            self.assertEqual(len(encoded), 1)
            self.assertEqual(out, orig_out)
            self.assertIn("stopping optional retries for batch", "\n".join(logs.output))
            self.assertNotIn("out of memory", "\n".join(logs.output))  # exception text not logged

        # Codex r3 P2: MemoryError during chunk 1 analysis must stop chunk 2 recovery too.
        class _OomTok:
            language = 50259
            sot_sequence = (50258, 50259, 50359)

            def decode(self, tokens: list[int]) -> str:
                raise MemoryError("oom during decode")

            def encode(self, text: str) -> list[int]:
                return []

        pipe_oom, calls_oom, enc_oom = self._pipeline([])
        with self.assertLogs("gs_speech", level="WARNING") as logs:
            _, out_oom = wrapped(pipe_oom, features, _OomTok(), self._options())
        self.assertEqual(calls_oom, [])
        self.assertEqual(enc_oom, [])
        self.assertEqual(out_oom, orig_out)
        self.assertIn("analysis hit resource error (MemoryError)", "\n".join(logs.output))

        # String initial_prompt also works cleanly during fallback.
        vocab2 = {2: "пред", 3: "clean"}
        pipe_str, calls_str, _ = self._pipeline([([3], -0.2, 0.01, 1.1)])
        wrapped2 = ext.with_batched_fallback(
            lambda self, f, t, o: ("batch_enc", [dict(orig_out[0])])
        )
        _, out_str = wrapped2(
            pipe_str,
            features[:1],
            self._tokenizer(vocab2),
            self._options(initial_prompt="DOT ELD"),
        )
        self.assertEqual(calls_str[0]["prompt"][:2], [100, 101])
        self.assertEqual(out_str[0]["tokens"], [3])

    def test_cap_boundaries_and_custom_ngram_and_disabled_thresholds(self) -> None:
        # Exact 4-token cap margin for budgets > 4, full budget when <= 4.
        self.assertFalse(ext._hit_cap(4, 439, 448))  # noqa: SLF001
        self.assertTrue(ext._hit_cap(4, 440, 448))  # noqa: SLF001
        self.assertFalse(ext._hit_cap(4, 15, 24))  # noqa: SLF001 - budget=20
        self.assertTrue(ext._hit_cap(4, 16, 24))  # noqa: SLF001 - budget=20
        self.assertFalse(ext._hit_cap(4, 3, 8))  # noqa: SLF001 - budget=4
        self.assertTrue(ext._hit_cap(4, 4, 8))  # noqa: SLF001 - budget=4

        # Custom no_repeat_ngram_size=8 tightens to 5 in penalized pass; 3 stays 3.
        vocab = {2: "пред", 3: "Clean speech."}
        loop_cr = ext.compression_ratio("пред" * 109)
        clean_cr = ext.compression_ratio(vocab[3])
        features = np.ones((1, 80, 10), dtype=np.float32)
        orig_out = [{"avg_logprob": -0.10, "no_speech_prob": 0.01, "tokens": [2] * 109}]
        wrapped = ext.with_batched_fallback(lambda self, f, t, o: ("batch_enc", list(orig_out)))
        for start_ngram, want_ngram in ((8, 5), (3, 3), (0, 5)):
            pipe, calls, _ = self._pipeline(
                [([2] * 109, -0.15, 0.01, loop_cr), ([3], -0.25, 0.02, clean_cr)]
            )
            opts = self._options(no_repeat_ngram_size=start_ngram)
            wrapped(pipe, features, self._tokenizer(vocab), opts)
            self.assertEqual(calls[1]["no_repeat_ngram_size"], want_ngram)

        # Disabled CR and LP thresholds still trigger on cap even when no_speech_prob is high.
        opts_none = self._options(
            compression_ratio_threshold=None, log_prob_threshold=None, max_new_tokens=20
        )
        self.assertEqual(ext._fallback_reasons(99.0, -5.0, 0.99, True, opts_none), ["cap"])  # noqa: SLF001

    def test_real_signatures_and_compression_ratio(self) -> None:
        import inspect

        from faster_whisper import BatchedInferencePipeline, WhisperModel
        from faster_whisper.transcribe import get_compression_ratio

        self.assertEqual(
            list(inspect.signature(BatchedInferencePipeline.generate_segment_batched).parameters),
            ["self", "features", "tokenizer", "options"],
        )
        self.assertEqual(
            list(inspect.signature(WhisperModel.generate_with_fallback).parameters),
            ["self", "encoder_output", "prompt", "tokenizer", "options"],
        )
        self.assertIn("hotwords", inspect.signature(WhisperModel.get_prompt).parameters)
        self.assertIn("prefix", inspect.signature(WhisperModel.get_prompt).parameters)
        for sample in ("", "hello world", "пред" * 109):
            self.assertAlmostEqual(
                ext.compression_ratio(sample), get_compression_ratio(sample), places=9
            )


class InstallTest(unittest.TestCase):
    """Against the real Speaches classes in this image."""

    def test_install_wraps_and_refuses(self) -> None:
        from faster_whisper import BatchedInferencePipeline, WhisperModel
        from speaches.executors.shared.base_model_manager import BaseModelManager
        from speaches.executors.whisper import WhisperModelManager

        orig_detect = WhisperModel.detect_language
        orig_batched = BatchedInferencePipeline.generate_segment_batched
        orig_transcribe = BatchedInferencePipeline.transcribe
        state = ext.install(
            {
                "GS_WHISPER_PERMITS": "1",
                "GS_MODEL_ALLOWLIST": "Systran/faster-whisper-large-v3",
                "GS_STT_LANGUAGES": "en,ru",
            }
        )
        self.assertIs(ext.install({}), state)  # second call is a no-op
        self.assertEqual(state.langs, frozenset({"en", "ru"}))
        self.assertTrue(state.fallback)
        self.assertTrue(
            hasattr(WhisperModelManager.handle_non_streaming_transcription_request, "__wrapped__")
        )
        self.assertIs(WhisperModel.detect_language.__wrapped__, orig_detect)
        self.assertIs(BatchedInferencePipeline.generate_segment_batched.__wrapped__, orig_batched)
        self.assertIs(BatchedInferencePipeline.transcribe.__wrapped__, orig_transcribe)

        class Dummy(BaseModelManager):
            def _load_fn(self, model_id: str) -> str:
                return model_id

        mgr = Dummy(ttl=-1)
        self.assertEqual(
            mgr.load_model("Systran/faster-whisper-large-v3").model_id,
            "Systran/faster-whisper-large-v3",
        )
        self.assertEqual(
            mgr.load_model("whisper-1").model_id, "whisper-1"
        )  # alias of the allowed id
        with self.assertRaises(HTTPException) as cm:
            mgr.load_model("Systran/faster-whisper-tiny")
        self.assertEqual(cm.exception.status_code, 403)

    def test_stream_refused_before_it_starts(self) -> None:
        from types import SimpleNamespace

        from speaches.executors.whisper import WhisperModelManager

        ext.install({})
        if ext.STATE.allow is None:
            self.skipTest("installed without an allowlist")
        with self.assertRaises(
            HTTPException
        ) as cm:  # raised by the call itself, not on first iteration
            WhisperModelManager.handle_transcription_request(
                object(), SimpleNamespace(model="Systran/faster-whisper-tiny", stream=True)
            )
        self.assertEqual(cm.exception.status_code, 403)

    def test_restricting_detect(self) -> None:
        detect = ext.restricting_detect(lambda self, **kw: ("lv", 0.321, LanguageSetTest.PROBS))
        self.assertEqual(detect(None, audio=None)[0], "lv")  # the language-ID listener's view
        with ext.restricted_languages(frozenset({"en", "ru"})):
            self.assertEqual(detect(None, audio=None)[:2], ("en", 0.264))  # inside a transcription
        self.assertEqual(detect(None, audio=None)[0], "lv")


class LangIdTest(unittest.TestCase):
    def client(self, whisper: FakeWhisper | None, **env: str) -> TestClient:
        return TestClient(langid.make_app(env=env, model=FakeModel(whisper)))

    def post(self, c: TestClient, data: bytes, ctype: str = "audio/wav", **kw):  # noqa: ANN003, ANN201
        return c.post("/v1/langid", files={"file": ("a", data, ctype)}, **kw)

    def test_ok_wav(self) -> None:
        w = FakeWhisper()
        r = self.post(self.client(w), wav_bytes())
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["language"], "ru")
        self.assertEqual(body["probabilities"], {"ru": 0.9, "en": 0.07, "uz": 0.03})
        self.assertEqual(
            (body["model"], body["revision"]), ("Systran/faster-whisper-large-v3", "edaa852")
        )
        self.assertAlmostEqual(body["audio_seconds"], 1.0, places=2)
        self.assertEqual(w.calls, 1)

    def test_wav_matches_speaches_decoder(self) -> None:
        from speaches.dependencies import audio_file_dependency
        from starlette.datastructures import Headers, UploadFile

        data = wav_bytes(2.0)
        ours = langid.decode(data, "audio/wav")
        theirs = audio_file_dependency(
            UploadFile(
                io.BytesIO(data), filename="a.wav", headers=Headers({"content-type": "audio/wav"})
            )
        ).data
        self.assertEqual(ours.shape, theirs.shape)
        self.assertLess(float(np.max(np.abs(ours - theirs))), 1e-3)

    def test_first_30_seconds_only(self) -> None:
        self.assertEqual(
            len(langid.decode(np.zeros(16000 * 40, "<i2").tobytes(), "audio/pcm")), 16000 * 30
        )

    def test_pcm(self) -> None:
        r = self.post(self.client(FakeWhisper()), np.zeros(8000, "<i2").tobytes(), "audio/pcm")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertAlmostEqual(r.json()["audio_seconds"], 0.5, places=2)

    def test_bad_inputs(self) -> None:
        c = self.client(FakeWhisper())
        self.assertEqual(self.post(c, b"", "audio/pcm").status_code, 400)  # empty
        self.assertEqual(self.post(c, b"\x00\x01\x02", "audio/pcm").status_code, 400)  # odd length
        self.assertEqual(self.post(c, b"not audio").status_code, 415)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(b"\x00\x00" * 800)
        self.assertEqual(self.post(c, buf.getvalue()).status_code, 415)  # 8 kHz
        self.assertEqual(
            self.post(c, wav_bytes()[:-1]).status_code, 400
        )  # truncated to an odd length
        self.assertEqual(c.post("/v1/langid", data={"x": "1"}).status_code, 400)  # no file field
        self.assertEqual(
            self.post(c, wav_bytes()[:-2]).status_code, 400
        )  # truncated by an even count
        riff = (
            b"RIFF"
            + (100).to_bytes(4, "little")
            + b"WAVE"
            + b"junk"
            + (10**6).to_bytes(4, "little")
            + b"\0" * 8
        )
        self.assertEqual(self.post(c, riff).status_code, 415)  # chunk past the RIFF boundary
        self.assertEqual(
            self.post(c, b"\0" * (16000 * 2 * 31 + 1), "audio/pcm").status_code, 400
        )  # odd, past 30 s
        self.assertEqual(c.app.state.slots.used, 0)

    def test_not_loaded(self) -> None:
        self.assertEqual(self.post(self.client(None), wav_bytes()).status_code, 503)
        self.assertEqual(self.client(None).get("/health").json()["model_loaded"], False)

    def test_too_big_refused_before_reading(self) -> None:
        r = self.post(self.client(FakeWhisper(), GS_LID_MAX_BYTES="1000"), wav_bytes())
        self.assertEqual(r.status_code, 413)

    def test_key(self) -> None:
        c = self.client(FakeWhisper(), GS_LID_API_KEY="k" * 40)
        self.assertEqual(self.post(c, wav_bytes()).status_code, 401)
        self.assertEqual(
            self.post(c, wav_bytes(), headers={"Authorization": "Bearer " + "k" * 40}).status_code,
            200,
        )

    def test_request_id(self) -> None:
        c = self.client(FakeWhisper())
        self.assertEqual(
            self.post(c, wav_bytes(), headers={"X-Request-Id": "job-42:a"}).json()["request_id"],
            "job-42:a",
        )
        self.assertIsNone(
            self.post(c, wav_bytes(), headers={"X-Request-Id": "bad id"}).json()["request_id"]
        )
        self.assertIsNone(self.post(c, wav_bytes()).json()["request_id"])

    def test_busy_cap_and_release(self) -> None:
        app = langid.make_app(
            env={"GS_LID_MAX_OUTSTANDING": "1"}, model=FakeModel(FakeWhisper(delay=0.5))
        )
        results: list[int] = []

        def call() -> None:
            with TestClient(app) as c:
                results.append(self.post(c, wav_bytes()).status_code)

        first = threading.Thread(target=call)
        first.start()
        time.sleep(0.2)
        call()
        first.join()
        self.assertEqual(sorted(results), [200, 503])
        time.sleep(0.05)
        self.assertEqual(app.state.slots.used, 0)

    def test_slot_released_when_detection_fails(self) -> None:
        class Boom(FakeWhisper):
            def detect_language(self, audio):  # noqa: ANN001, ANN201
                raise RuntimeError("cuda")

        app = langid.make_app(env={}, model=FakeModel(Boom()))
        with TestClient(app, raise_server_exceptions=False) as c:
            self.assertEqual(self.post(c, wav_bytes()).status_code, 500)
        time.sleep(0.05)
        self.assertEqual(app.state.slots.used, 0)


class BorrowTest(unittest.TestCase):
    """SpeachesWhisper.use never calls the lazy loader and holds a reference while in use."""

    def model(self, sdm):  # noqa: ANN001, ANN201
        m = langid.SpeachesWhisper("m", "int8")
        m._manager = lambda: type("M", (), {"loaded_models": {"m": sdm} if sdm else {}})()  # noqa: SLF001
        return m

    def test_borrow(self) -> None:
        from speaches.executors.shared.base_model_manager import SelfDisposingModel

        loads = []
        sdm = SelfDisposingModel("m", load_fn=lambda: loads.append(1) or "weights", ttl=-1)
        with self.model(sdm).use() as w:  # registered but not loaded: no load
            self.assertIsNone(w)
        self.assertEqual(loads, [])
        sdm.model = "weights"
        with self.model(sdm).use() as w:
            self.assertEqual((w, sdm.ref_count), ("weights", 1))
        self.assertEqual(sdm.ref_count, 0)
        with self.model(None).use() as w:  # not registered
            self.assertIsNone(w)


class AdmissionTest(unittest.TestCase):
    KEY = "k" * 40

    def app(self, max_body: int = 1 << 20, **kw):  # noqa: ANN003, ANN201
        inner = FastAPI()
        state = {"now": 0, "peak": 0, "bodies": [], "calls": 0}

        @inner.post("/v1/audio/transcriptions")
        async def t(request: Request) -> str:
            state["calls"] += 1
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
            state["bodies"].append(await request.body())
            await asyncio.sleep(0.1)
            state["now"] -= 1
            return "ok"

        inner.get("/api/ps")(lambda: "ps")
        inner.post("/v1/models/{m:path}")(lambda m: "dl")
        return ext.Admission(inner, 1, self.KEY, max_body, **kw), state

    def run_async(self, app, calls):  # noqa: ANN001, ANN201
        import httpx

        async def go():  # noqa: ANN202
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://x"
            ) as c:
                return await asyncio.gather(*(call(c) for call in calls))

        return asyncio.run(go())

    def auth(self) -> dict:
        return {"Authorization": "Bearer " + self.KEY}

    def test_one_at_a_time_and_body_intact(self) -> None:
        app, state = self.app()
        calls = [
            lambda c, i=i: c.post(
                "/v1/audio/transcriptions", content=b"x" * (1000 + i), headers=self.auth()
            )
            for i in range(4)
        ]
        self.assertEqual([r.status_code for r in self.run_async(app, calls)], [200] * 4)
        self.assertEqual(state["peak"], 1)
        self.assertEqual(sorted(len(b) for b in state["bodies"]), [1000, 1001, 1002, 1003])

    def test_slow_upload_holds_nothing(self) -> None:
        app, state = self.app()

        async def slow_body():  # noqa: ANN202
            yield b"a"
            await asyncio.sleep(0.6)  # a phone on a bad link
            yield b"b"

        t0 = []

        async def fast(c):  # noqa: ANN001, ANN202
            await asyncio.sleep(0.05)
            start = time.perf_counter()
            r = await c.post("/v1/audio/transcriptions", content=b"z", headers=self.auth())
            t0.append(time.perf_counter() - start)
            return r

        rs = self.run_async(
            app,
            [
                lambda c: c.post(
                    "/v1/audio/transcriptions", content=slow_body(), headers=self.auth()
                ),
                fast,
            ],
        )
        self.assertEqual([r.status_code for r in rs], [200, 200])
        self.assertLess(t0[0], 0.4)  # did not wait for the slow upload
        self.assertIn(b"ab", state["bodies"])

    def test_body_cap(self) -> None:
        app, _ = self.app(max_body=100)
        r = self.run_async(
            app,
            [lambda c: c.post("/v1/audio/transcriptions", content=b"x" * 101, headers=self.auth())],
        )[0]
        self.assertEqual(r.status_code, 413)

    def test_large_body_replayed_in_pieces_intact(self) -> None:
        app, state = self.app(max_body=1 << 22)
        data = bytes(range(256)) * 4096  # 1 MiB, 16 replay pieces
        r = self.run_async(
            app, [lambda c: c.post("/v1/audio/transcriptions", content=data, headers=self.auth())]
        )[0]
        self.assertEqual(r.status_code, 200)
        self.assertEqual(state["bodies"], [data])

    def test_auth_like_speaches(self) -> None:
        app, state = self.app()
        rs = self.run_async(
            app,
            [
                lambda c: c.post("/v1/audio/transcriptions", content=b"x"),
                lambda c: c.post(
                    "/v1/audio/transcriptions",
                    content=b"x",
                    headers={"Authorization": "Bearer wrong"},
                ),
                lambda c: c.post(
                    "/v1/audio/transcriptions",
                    content=b"x",
                    headers={"Authorization": "bearer " + self.KEY},
                ),
            ],
        )
        self.assertEqual(
            [r.status_code for r in rs], [403, 403, 200]
        )  # scheme in any case, as HTTPBearer
        self.assertEqual(state["calls"], 1)

    def test_too_many_pending(self) -> None:
        app, _ = self.app(max_pending=2)
        calls = [
            lambda c: c.post("/v1/audio/transcriptions", content=b"x", headers=self.auth())
            for _ in range(4)
        ]
        codes = sorted(r.status_code for r in self.run_async(app, calls))
        self.assertEqual(codes, [200, 200, 503, 503])
        self.assertEqual(app.pending, 0)

    def test_disconnect_while_queued_is_dropped(self) -> None:
        app, state = self.app()

        async def go() -> None:
            async def holder_receive():  # noqa: ANN202
                return {"type": "http.request", "body": b"a", "more_body": False}

            sent = []

            async def send(m) -> None:  # noqa: ANN001
                sent.append(m)

            scope = {
                "type": "http",
                "method": "POST",
                "path": "/v1/audio/transcriptions",
                "headers": [(b"authorization", ("Bearer " + self.KEY).encode())],
                "query_string": b"",
                "root_path": "",
                "scheme": "http",
                "server": ("x", 80),
                "client": ("c", 1),
                "http_version": "1.1",
                "raw_path": b"/v1/audio/transcriptions",
            }
            first = asyncio.create_task(app(scope, holder_receive, send))
            await asyncio.sleep(0.02)  # the first one holds the permit for 0.1 s
            msgs = [{"type": "http.request", "body": b"b", "more_body": False}]

            async def leaving_receive():  # noqa: ANN202
                if msgs:
                    return msgs.pop(0)
                await asyncio.sleep(0.01)
                return {"type": "http.disconnect"}

            await app(scope, leaving_receive, send)
            await first

        asyncio.run(go())
        self.assertEqual(state["calls"], 1)  # the second never reached the app
        self.assertEqual((app.pending, app.running), (0, 0))
        self.assertFalse(app._sem.locked())  # noqa: SLF001 - the permit is free again

    def test_disconnect_wins_a_tie_with_the_permit(self) -> None:
        app, state = self.app()

        async def go() -> None:
            msgs = [
                {"type": "http.request", "body": b"a", "more_body": False},
                {"type": "http.disconnect"},
            ]

            async def receive():  # noqa: ANN202 - the disconnect is already there when the permit is free
                return msgs.pop(0) if msgs else {"type": "http.disconnect"}

            async def send(m) -> None:  # noqa: ANN001
                pass

            scope = {
                "type": "http",
                "method": "POST",
                "path": "/v1/audio/transcriptions",
                "headers": [(b"authorization", ("Bearer " + self.KEY).encode())],
                "query_string": b"",
                "root_path": "",
                "scheme": "http",
                "server": ("x", 80),
                "client": ("c", 1),
                "http_version": "1.1",
                "raw_path": b"/v1/audio/transcriptions",
            }
            await app(scope, receive, send)

        asyncio.run(go())
        self.assertEqual(state["calls"], 0)
        self.assertFalse(app._sem.locked())  # noqa: SLF001
        self.assertEqual((app.pending, app.running), (0, 0))

    def test_cancelled_while_queued_strands_nothing(self) -> None:
        app, state = self.app()

        async def go() -> None:
            app._sem = asyncio.Semaphore(1)  # noqa: SLF001
            await app._sem.acquire()  # noqa: SLF001 - someone else holds the permit

            async def receive():  # noqa: ANN202 - the client stays
                await asyncio.sleep(10)
                return {"type": "http.disconnect"}

            task = asyncio.create_task(app._acquire_unless_gone(receive))  # noqa: SLF001
            await asyncio.sleep(0.05)
            app._sem.release()  # noqa: SLF001 - the permit is granted to the waiter...
            task.cancel()  # ...and the request is cancelled in the same instant
            with self.assertRaises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0.05)
            self.assertFalse(app._sem.locked())  # noqa: SLF001 - nobody holds it

        asyncio.run(go())

    def test_stalled_reader_releases_the_permit(self) -> None:
        app, state = self.app(send_timeout=0.2)

        async def go() -> None:
            async def receive():  # noqa: ANN202
                return {"type": "http.request", "body": b"a", "more_body": False}

            async def stuck_send(m) -> None:  # noqa: ANN001
                await asyncio.sleep(10)

            scope = {
                "type": "http",
                "method": "POST",
                "path": "/v1/audio/transcriptions",
                "headers": [(b"authorization", ("Bearer " + self.KEY).encode())],
                "query_string": b"",
                "root_path": "",
                "scheme": "http",
                "server": ("x", 80),
                "client": ("c", 1),
                "http_version": "1.1",
                "raw_path": b"/v1/audio/transcriptions",
            }
            with self.assertRaises(TimeoutError):
                await app(scope, receive, stuck_send)

        asyncio.run(go())
        self.assertFalse(app._sem.locked())  # noqa: SLF001
        self.assertEqual((app.pending, app.running), (0, 0))

    def test_model_admin_blocked(self) -> None:
        app, _ = self.app()
        c = TestClient(app)
        self.assertEqual(c.post("/api/ps/Systran/faster-whisper-large-v3").status_code, 403)
        self.assertEqual(c.delete("/api/ps/Systran/faster-whisper-large-v3").status_code, 403)
        self.assertEqual(c.delete("/v1/models/Systran/faster-whisper-large-v3").status_code, 403)
        self.assertEqual(c.get("/api/ps").status_code, 200)  # the probe's read
        self.assertEqual(
            c.post("/v1/models/Systran/faster-whisper-large-v3").status_code, 200
        )  # the warm-up


class PortRouterTest(unittest.TestCase):
    def test_dispatch_by_local_port(self) -> None:
        main, lid = FastAPI(), FastAPI()
        main.get("/who")(lambda: "main")
        lid.get("/who")(lambda: "lid")
        router = PortRouter(main, lid, 8002)
        self.assertEqual(TestClient(router, base_url="http://x:8000").get("/who").json(), "main")
        self.assertEqual(TestClient(router, base_url="http://x:8002").get("/who").json(), "lid")
        off = PortRouter(main, None, 0)
        self.assertEqual(TestClient(off, base_url="http://x:8002").get("/who").json(), "main")


if __name__ == "__main__":
    unittest.main()
