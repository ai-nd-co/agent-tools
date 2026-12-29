from __future__ import annotations

import http.client
import io
import json
import threading
import time
import wave
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from agent_tools import qwen_tts, remote_tts, tts
from agent_tools.qwen_tts import (
    ATTEMPTS,
    QWEN_SAMPLE_RATE,
    QwenSynthesisError,
    QwenVoice,
    language_of,
    load_qwen_voice,
    split_for_reading,
)
from agent_tools.tts import resolve_tts_engine, resolve_tts_options, synthesize_wav
from agent_tools.tts_server import TtsHttpServer, TtsService, TtsServiceBusy

TOKEN = "qwen-test-token-0123456789abcdef-0123456789"


class FakeRuntime:
    """Says every part with a tone of 0.07 s per character, like the real voice."""

    def __init__(self, *, bad: list[str] | None = None, wait: float = 0.0) -> None:
        self.calls: list[dict[str, Any]] = []
        self.bad = list(bad or [])
        self.wait = wait

    def stream(self, **options: Any) -> Iterator[tuple[np.ndarray, int]]:
        self.calls.append(options)
        time.sleep(self.wait)
        kind = self.bad.pop(0) if self.bad else "good"
        frames = options["max_new_tokens"] if kind == "endless" else len(options["text"]) * 0.875
        size = int(frames / 12.5 * QWEN_SAMPLE_RATE)
        sound = (0.25 * np.sin(np.arange(size) * 0.05)).astype(np.float32)
        if kind == "constant":
            sound[:] = 0.25
        if kind == "silent":
            sound[:] = 0
        if kind == "click":
            sound[2:] = 0
        if kind == "empty":
            sound = sound[:0]
        if kind == "broken":
            sound[5] = np.nan
        for start in range(0, sound.size, 15_360):
            yield sound[start : start + 15_360], QWEN_SAMPLE_RATE
            if kind == "engine error":
                raise RuntimeError("qt_synthesize failed")


def _texts(text: str) -> list[str]:
    return [part.text for part in split_for_reading(text)]


def _seconds(wav: bytes) -> float:
    with wave.open(io.BytesIO(wav)) as handle:
        return handle.getnframes() / handle.getframerate()


def test_parts_are_whole_sentences_and_nothing_is_lost() -> None:
    text = "One. " + "Two words here, and some more of them. " * 20 + "\n\nLast one"
    parts = _texts(text)
    assert all(len(part) <= 300 for part in parts)
    assert " ".join(parts).split() == text.split()
    assert all(part.endswith(".") for part in parts[:-1])


def test_a_long_sentence_is_cut_at_a_clause_then_at_a_space_then_anywhere() -> None:
    clause = _texts("слово " * 30 + "слово, " + "слово " * 40)
    assert clause[0].endswith("слово,") and len(clause) == 2
    words = _texts("word " * 100)
    assert " ".join(words).split() == ["word"] * 100 and max(map(len, words)) <= 300
    assert "".join(_texts("x" * 700)) == "x" * 700


def test_each_part_is_read_in_its_own_language() -> None:
    parts = split_for_reading("Готово. Смотри PR в k3s. The export works again. Всё.")
    assert [part.language for part in parts] == ["russian", "english", "russian"]
    assert language_of("Запустил speech-stt в k3s-gpu-cluster") == "russian"
    assert language_of("The word да means yes in Russian") == "english"
    assert language_of("123") is None


def test_numbers_take_the_language_around_them() -> None:
    listed = split_for_reading("1. Готово\n2. Проверил\n15")
    assert [part.language for part in listed] == ["russian"]
    parts = split_for_reading("Итого:\n2500\n" + "9 " * 200)
    assert len(parts) > 1 and {part.language for part in parts} == {"russian"}
    assert {part.language for part in split_for_reading("12\n13")} == {"english"}
    assert {part.language for part in split_for_reading("9 " * 200 + "\nготово")} == {"russian"}


def test_decoration_is_not_read_but_a_lone_sign_is() -> None:
    assert _texts("… --- !!!\n***\n=====\n~ ~ ~\n—") == []
    for sign in ("+", "-", "/", "%", "=", "<", ">", "==", ">="):
        assert _texts(f"8\n{sign}\n2") == [f"8 {sign} 2"]


def test_control_characters_do_not_end_the_text() -> None:
    assert _texts("Hello\x00world\x07 again") == ["Hello world again"]


def test_nothing_to_read_is_refused() -> None:
    with pytest.raises(QwenSynthesisError):
        QwenVoice(FakeRuntime()).read("---", voice="aiden")


def test_a_reading_joins_the_parts_with_a_pause() -> None:
    runtime = FakeRuntime()
    reading = QwenVoice(runtime).read("Готово. It works.", voice="ryan")
    assert [call["lang"] for call in runtime.calls] == ["russian", "english"]
    assert {call["speaker"] for call in runtime.calls} == {"ryan"}
    assert (reading.parts, reading.language) == (2, "russian")
    assert _seconds(reading.wav) == pytest.approx((7 + 9) * 0.07 + 0.15, abs=0.01)


@pytest.mark.parametrize(
    "kind", ["endless", "silent", "click", "constant", "empty", "broken", "engine error"]
)
def test_an_unusable_part_is_read_again_and_then_refused(kind: str) -> None:
    runtime = FakeRuntime(bad=[kind])
    reading = QwenVoice(runtime).read("It works.", voice="aiden")
    assert len(runtime.calls) == 2 and _seconds(reading.wav) == pytest.approx(0.63, abs=0.01)
    runtime = FakeRuntime(bad=[kind] * ATTEMPTS)
    with pytest.raises(QwenSynthesisError):
        QwenVoice(runtime).read("It works.", voice="aiden")


def test_loading_says_what_is_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    monkeypatch.delenv(qwen_tts.ENV_QWEN_TALKER, raising=False)
    with pytest.raises(QwenSynthesisError, match=qwen_tts.ENV_QWEN_TALKER):
        load_qwen_voice()


# --- the engine in agent-tools ---


def test_auto_never_picks_qwen_and_the_defaults_stay() -> None:
    assert resolve_tts_engine("The export works again.") == "kokoro"
    assert resolve_tts_engine("Экспорт снова работает.") == "silero"
    assert resolve_tts_engine("Экспорт снова работает.", engine="qwen") == "qwen"


def test_qwen_options() -> None:
    russian = resolve_tts_options("Экспорт снова работает.", engine="qwen")
    assert (russian.voice, russian.language) == ("aiden", "ru")
    assert resolve_tts_options("Done.", engine="qwen", voice="Vivian").voice == "vivian"
    for wrong in ({"voice": "eugene"}, {"speed": 1.2}, {"language": "j"}):
        with pytest.raises(ValueError):
            resolve_tts_options("Done.", engine="qwen", **wrong)  # type: ignore[arg-type]


@pytest.fixture
def configured(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    monkeypatch.setenv("CLAUDE_TOOLS_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("AGENT_TOOLS_TTS_BACKEND", "auto")
    monkeypatch.setenv("SPEECH_API_KEY", TOKEN)
    monkeypatch.setenv("SPEECH_BASE_URL", "https://speech.example/v1")


def test_qwen_goes_to_its_own_path_with_the_text_as_written(
    configured: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    class Answer(io.BytesIO):
        pass

    def answer(req: Any, *, timeout: float) -> Any:
        seen.append((req.full_url, json.loads(req.data)))
        return Answer(QwenVoice(FakeRuntime()).read("Готово.", voice="aiden").wav)

    monkeypatch.setattr(remote_tts, "_open", answer)
    result = synthesize_wav("Готово: PR 12 в k3s.", engine="qwen", device="cpu")
    url, body = seen[0]
    assert url == "https://speech.example/v1/audio/speech-qwen"
    assert body["input"] == "Готово: PR 12 в k3s."
    assert (body["model"], body["voice"]) == ("qwen3-tts", "aiden")
    assert (result.engine, result.backend, result.voice) == ("qwen", "remote", "aiden")


@pytest.mark.parametrize("backend", [None, "auto", "remote"])
def test_qwen_never_falls_back(
    configured: None, monkeypatch: pytest.MonkeyPatch, backend: str | None
) -> None:
    def refuse(req: Any, *, timeout: float) -> Any:
        raise TimeoutError("timed out")

    monkeypatch.setattr(remote_tts, "_open", refuse)
    monkeypatch.setattr(tts, "_SYNTHESIS_ENGINES", {})
    with pytest.raises(remote_tts.RemoteTtsError, match="unreachable"):
        synthesize_wav("Готово.", engine="qwen", backend=backend)


def test_qwen_has_no_local_form() -> None:
    with pytest.raises(ValueError, match="never locally"):
        synthesize_wav("Готово.", engine="qwen", backend="local")


# --- the server ---


def _service(runtime: FakeRuntime, **options: Any) -> TtsService:
    service = TtsService(
        bearer_token=TOKEN, engines=("qwen",), qwen_voice=QwenVoice(runtime), **options
    )
    service.prewarm()
    return service


def _post(server: TtsHttpServer, path: str, body: dict[str, Any], token: str = TOKEN) -> Any:
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=20)
    connection.request(
        "POST",
        path,
        json.dumps(body).encode(),
        {"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, dict(response.getheaders()), data


@pytest.fixture
def served() -> Any:
    runtime = FakeRuntime()
    server = TtsHttpServer(("127.0.0.1", 0), _service(runtime))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, runtime
    server.shutdown()
    server.server_close()


QWEN = "/v1/audio/speech-qwen"


def test_the_route_serves_qwen_and_only_qwen(served: Any) -> None:
    server, runtime = served
    status, headers, wav = _post(server, QWEN, {"model": "qwen3-tts", "input": "Готово. Done."})
    assert status == 200 and headers["X-TTS-Engine"] == "qwen"
    assert headers["X-TTS-Language"] == "ru-RU" and _seconds(wav) > 0.5
    assert runtime.calls[-1]["speaker"] == "aiden"
    for path, body in (
        ("/v1/audio/speech-ru", {"model": "silero-v5-ru", "input": "Готово."}),
        ("/v1/tts", {"requestId": "a", "text": "Done.", "language": "en-US"}),
        (QWEN, {"model": "silero-v5-ru", "input": "Готово."}),
        (QWEN, {"model": "qwen3-tts", "voice": "eugene", "input": "Готово."}),
        (QWEN, {"model": "qwen3-tts", "input": "Готово.", "speed": 1.5}),
        (QWEN, {"model": "qwen3-tts", "input": "a" * 4001}),
    ):
        assert _post(server, path, body)[0] == 400, (path, body)
    assert _post(server, QWEN, {"model": "qwen3-tts", "input": "x"}, token="b" * 40)[0] == 401


def test_the_longest_text_fits_the_audio_limit(served: Any) -> None:
    server, _ = served
    text = ("Экспорт снова работает, я проверил его. " * 100)[:4000]
    status, _, wav = _post(server, QWEN, {"model": "qwen3-tts", "input": text})
    assert status == 200 and len(wav) > 12 * 1024 * 1024


def test_an_ordinary_server_does_not_serve_qwen() -> None:
    service = TtsService(bearer_token=TOKEN)
    assert service.engines == ("kokoro", "silero")


def test_a_second_listener_waits_for_a_turn_and_not_forever() -> None:
    runtime = FakeRuntime()
    service = _service(runtime, qwen_queue_seconds=5)
    runtime.wait = 0.3
    done: list[int] = []

    def listen() -> None:
        from agent_tools.tts_server import TtsRequest

        request = TtsRequest("r", "Done.", "auto", voice="aiden", engine="qwen")
        done.append(service.synthesize(request).duration_ms)

    threads = [threading.Thread(target=listen) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(done) == 3

    from agent_tools.tts_server import TtsRequest

    impatient = _service(FakeRuntime(), qwen_queue_seconds=0.05)
    impatient._job_lock.acquire()
    with pytest.raises(TtsServiceBusy):
        impatient.synthesize(TtsRequest("r", "Done.", "auto", engine="qwen"))


def test_a_waiting_request_does_not_start_on_a_server_that_timed_out() -> None:
    from agent_tools.tts_server import TtsRequest, TtsServiceUnavailable, TtsSynthesisTimedOut

    runtime = FakeRuntime()
    service = _service(runtime, synthesis_timeout_seconds=0.2)
    runtime.wait = 0.6
    errors: list[type[BaseException]] = []

    def listen(text: str) -> None:
        try:
            service.synthesize(TtsRequest("r", text, "auto", engine="qwen"))
        except Exception as exc:
            errors.append(type(exc))

    first = threading.Thread(target=listen, args=("First.",))
    second = threading.Thread(target=listen, args=("Second.",))
    first.start()
    time.sleep(0.05)
    second.start()
    first.join()
    second.join()
    assert errors == [TtsSynthesisTimedOut, TtsServiceUnavailable]
    assert "Second." not in [call["text"] for call in runtime.calls]
    assert service._job_lock.acquire(timeout=1)


@pytest.mark.parametrize(
    ("body", "said"),
    [
        (b'{"error": {"code": "busy", "message": "my secret"}}', "busy"),
        (b'{"detail": "my secret"}', "422"),
        (b'{"error": {"code": "my secret"}}', "422"),
        (b'{"detail": [{"input": "my secret' + b"x" * 4000 + b'"}]}', "422"),
        (b"<html>my secret</html>", "422"),
    ],
)
def test_an_error_never_repeats_the_spoken_text(
    configured: None, monkeypatch: pytest.MonkeyPatch, body: bytes, said: str
) -> None:
    from email.message import Message
    from urllib.error import HTTPError

    def refuse(req: Any, *, timeout: float) -> Any:
        raise HTTPError(req.full_url, 422, "", Message(), io.BytesIO(body))

    monkeypatch.setattr(remote_tts, "_open", refuse)
    with pytest.raises(remote_tts.RemoteTtsError) as caught:
        synthesize_wav("my secret", engine="qwen")
    assert said in str(caught.value) and "secret" not in str(caught.value)
