from __future__ import annotations

import base64
import hashlib
import http.server
import json
import socket
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

import agent_tools.zcode_bridge as bridge
import agent_tools.zcode_relay as relay
from agent_tools.zcode_relay import (
    RelayClosedError,
    RelayConflictError,
    RelayFrameIdentity,
    RelayTerminalV2,
    RelayV2Login,
    WebSocketConnection,
    ZCodeRelayError,
)

DEVICE_SID = "d_fixtureDeviceSid000001"
MID = "0f0e0d0c-0b0a-4908-8706-050403020100"
TOKEN = "A" * 21 + "w"


class FakeWs2Server:
    """Plays the relay's ws2 endpoint for one terminal connection."""

    def __init__(self, script: Callable[[FakeWs2Server, WebSocketConnection], None]) -> None:
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        self.script = script
        self.request_target = ""
        self.received: list[dict[str, object]] = []
        self.errors: list[BaseException] = []
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/api/v1/remote/ws2"

    def receive_json(self, connection: WebSocketConnection) -> dict[str, object]:
        opcode, payload = connection.receive()
        assert opcode == 1
        message = json.loads(payload)
        self.received.append(message)
        return message

    def _serve(self) -> None:
        client, _ = self.listener.accept()
        try:
            client.settimeout(5.0)
            head = b""
            while b"\r\n\r\n" not in head:
                head += client.recv(4096)
            lines = head.decode("latin1").split("\r\n")
            self.request_target = lines[0].split(" ")[1]
            key = next(
                line.split(":", 1)[1].strip()
                for line in lines
                if line.lower().startswith("sec-websocket-key:")
            )
            accept = base64.b64encode(
                hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
            ).decode()
            client.sendall(
                (
                    "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                    f"Connection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("ascii")
            )
            connection = WebSocketConnection(client, expect_masked=True, send_masked=False)
            self.script(self, connection)
        except BaseException as exc:  # noqa: BLE001 - surfaced through .errors
            self.errors.append(exc)
        finally:
            self.done.set()

    def close(self) -> None:
        self.listener.close()


def _terminal(server: FakeWs2Server, **kwargs: object) -> RelayTerminalV2:
    return RelayTerminalV2(
        load_login=lambda: RelayV2Login(
            DEVICE_SID, MID, "https://zcode.z.ai", "user-fixture", "jwt-fixture"
        ),
        request_token=lambda origin, jwt, timeout: TOKEN,
        ws_url=lambda _origin: server.url,
        **kwargs,  # type: ignore[arg-type]
    )


def _ack(status: str = "matched", device_sid: str = DEVICE_SID) -> dict[str, object]:
    return {
        "type": "auth_ack",
        "device_sid": device_sid,
        "terminal_sid": "t_fixture",
        "pair_status": status,
        "server_ts": int(time.time()),
    }


def test_terminal_v2_handshake_and_data_plane() -> None:
    released = threading.Event()

    def script(server: FakeWs2Server, connection: WebSocketConnection) -> None:
        server.receive_json(connection)
        connection.send_json(_ack())
        connection.send_json(
            {"type": "data", "payload": {"zcode_type": "mobile-task-view-request"}}
        )
        server.receive_json(connection)
        server.receive_json(connection)
        released.wait(5.0)

    server = FakeWs2Server(script)
    terminal = _terminal(server)
    payloads: list[object] = []
    delivered = threading.Event()

    def handler(payload: object) -> None:
        payloads.append(payload)
        delivered.set()

    terminal.set_payload_handler(handler)
    try:
        terminal.connect(timeout_seconds=5.0)
        assert delivered.wait(5.0)
        terminal.send_payload({"zcode_type": "bootstrap-request", "requestId": "r1"})
        terminal.heartbeat()
        deadline = time.monotonic() + 5.0
        while len(server.received) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        released.set()
        terminal.close()
        server.close()

    assert server.errors == []
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(server.request_target).query)
    # Desktop's own mid, as in its QR link; the relay leaves a foreign mid waiting.
    assert query == {"token": [TOKEN], "mid": [MID]}
    auth_init, data, heartbeat = server.received
    # The relay's strict V2 schema: no role, no challenge, client_ts in seconds.
    assert set(auth_init) == {"type", "device_sid", "meta", "client_ts"}
    assert auth_init["type"] == "auth_init"
    assert auth_init["device_sid"] == DEVICE_SID
    assert isinstance(auth_init["client_ts"], int) and auth_init["client_ts"] < 10**11
    assert data["type"] == "data"
    assert data["payload"] == {"zcode_type": "bootstrap-request", "requestId": "r1"}
    assert set(heartbeat) == {"type", "client_ts"}
    assert heartbeat["type"] == "pair_status_query"
    assert payloads == [{"zcode_type": "mobile-task-view-request"}]
    assert not terminal.failed


def test_terminal_v2_waits_for_desktop_to_join() -> None:
    def script(server: FakeWs2Server, connection: WebSocketConnection) -> None:
        server.receive_json(connection)
        connection.send_json(_ack("waiting"))
        query = server.receive_json(connection)
        assert query["type"] == "pair_status_query"
        connection.send_json({"type": "pair_status_ack", "pair_status": "matched"})
        time.sleep(0.2)

    server = FakeWs2Server(script)
    terminal = _terminal(server)
    try:
        terminal.connect(timeout_seconds=5.0)
        assert server.done.wait(5.0)
    finally:
        terminal.close()
        server.close()
    assert server.errors == []


def test_terminal_v2_handshake_is_bounded_even_while_the_relay_pings() -> None:
    def script(server: FakeWs2Server, connection: WebSocketConnection) -> None:
        server.receive_json(connection)
        connection.send_json(_ack("waiting"))
        try:
            for _ in range(100):
                connection._send(9, b"")
                time.sleep(0.05)
        except OSError:
            pass
        except ZCodeRelayError:
            pass

    server = FakeWs2Server(script)
    terminal = _terminal(server)
    started = time.monotonic()
    try:
        with pytest.raises(ZCodeRelayError, match="relay_auth_timeout"):
            terminal.connect(timeout_seconds=0.5)
    finally:
        server.close()
    assert time.monotonic() - started < 3.0


@pytest.mark.parametrize(
    "code, kind, expected",
    [
        ("KICKED", RelayConflictError, "relay_session_conflict"),
        ("AUTH_FAILED", ZCodeRelayError, "relay_auth_failed"),
        ("DEVICE_OFFLINE", RelayClosedError, "relay_desktop_offline"),
        ("INTERNAL", ZCodeRelayError, "relay_internal_error"),
        ("SOMETHING_NEW", ZCodeRelayError, "relay_error"),
    ],
)
def test_terminal_v2_maps_relay_errors(
    code: str, kind: type[ZCodeRelayError], expected: str
) -> None:
    def script(server: FakeWs2Server, connection: WebSocketConnection) -> None:
        server.receive_json(connection)
        connection.send_json({"type": "error", "code": code, "message": "fixture"})
        time.sleep(0.2)

    server = FakeWs2Server(script)
    try:
        with pytest.raises(kind) as failure:
            _terminal(server).connect(timeout_seconds=5.0)
    finally:
        server.close()
    assert failure.value.code == expected


def test_terminal_v2_refuses_an_ack_for_another_device() -> None:
    def script(server: FakeWs2Server, connection: WebSocketConnection) -> None:
        server.receive_json(connection)
        connection.send_json(_ack(device_sid="d_someoneElse0000000000"))
        time.sleep(0.2)

    server = FakeWs2Server(script)
    try:
        with pytest.raises(ZCodeRelayError, match="relay_schema_drift"):
            _terminal(server).connect(timeout_seconds=5.0)
    finally:
        server.close()


def test_terminal_v2_desktop_leaving_fails_the_generation_for_reconnect() -> None:
    def script(server: FakeWs2Server, connection: WebSocketConnection) -> None:
        server.receive_json(connection)
        connection.send_json(_ack())
        connection.send_json({"type": "pair_status_ack", "pair_status": "waiting"})
        time.sleep(0.5)

    server = FakeWs2Server(script)
    terminal = _terminal(server)
    try:
        terminal.connect(timeout_seconds=5.0)
        assert terminal.wait_failed(5.0)
    finally:
        terminal.close()
        server.close()
    assert isinstance(terminal.failure, RelayClosedError)
    assert terminal.failure.code == "relay_desktop_offline"


# Desktop credential store fixtures


def _seal(plain: str, key: bytes) -> str:
    iv = b"\x01" * 12
    sealed = AESGCM(key).encrypt(iv, plain.encode(), None)
    parts = (iv, sealed[-16:], sealed[:-16])
    return ".".join(base64.urlsafe_b64encode(part).rstrip(b"=").decode() for part in parts)


def _v1(plain: str, home: Path) -> str:
    key = hashlib.sha256(relay.credential_secret(home=home.resolve()).encode()).digest()
    return "enc:v1:" + _seal(plain, key)


OS_KEY = bytes(range(32))


def _v2os(plain: str, key: bytes = OS_KEY) -> str:
    return f"enc:v2:os:{hashlib.sha256(key).hexdigest()[:24]}:{_seal(plain, key)}"


def _write_store(
    home: Path,
    *,
    device: dict[str, object] | None = None,
    seal: Callable[[str], str],
    user_id: str = "user-fixture",
) -> None:
    root = home / ".zcode" / "v2"
    root.mkdir(parents=True)
    settings = {
        "webRemoteControlRelayV2Device": device
        if device is not None
        else {
            "deviceSid": DEVICE_SID,
            "userId": "user-fixture",
            "endpointOrigin": "https://zcode.z.ai",
        }
    }
    credentials = {
        "oauth:active_provider": seal("zai"),
        "oauth:zai:user_info": seal(json.dumps({"id": user_id, "name": "fixture"})),
        "zcodejwttoken": seal("header.payload.signature"),
    }
    for name, value in (
        ("setting.json", settings),
        ("credentials.json", credentials),
        ("telemetry-state.json", {"deviceMid": MID, "lastDailyActiveDate": "2026-12-17"}),
    ):
        path = root / name
        path.write_text(json.dumps(value), encoding="utf-8")
        path.chmod(0o600)


posix_store = pytest.mark.skipif(sys.platform == "win32", reason="POSIX store permissions")


@posix_store
def test_login_reuses_desktop_legacy_encrypted_session(tmp_path: Path) -> None:
    _write_store(tmp_path, seal=lambda plain: _v1(plain, tmp_path))

    login = relay.load_relay_v2_login(tmp_path)

    assert (login.device_sid, login.device_mid, login.endpoint_origin, login.jwt) == (
        DEVICE_SID, MID, "https://zcode.z.ai", "header.payload.signature"
    )
    assert "header.payload.signature" not in repr(login)


@posix_store
def test_login_reads_the_os_protected_store_with_the_keyring_key(tmp_path: Path) -> None:
    _write_store(tmp_path, seal=_v2os)
    paths: list[Path] = []

    def load_key(path: Path) -> bytes:
        paths.append(path)
        return OS_KEY

    login = relay.load_relay_v2_login(tmp_path, load_key=load_key)

    assert login.jwt == "header.payload.signature"
    assert set(paths) == {tmp_path.resolve() / ".zcode" / "v2" / "credentials.json"}


@posix_store
def test_login_refuses_a_key_that_does_not_match_the_store(tmp_path: Path) -> None:
    _write_store(tmp_path, seal=_v2os)

    with pytest.raises(ZCodeRelayError, match="credential_key_mismatch"):
        relay.load_relay_v2_login(tmp_path, load_key=lambda _path: bytes(32))


@posix_store
def test_login_refuses_another_signed_in_account(tmp_path: Path) -> None:
    _write_store(tmp_path, seal=lambda plain: _v1(plain, tmp_path), user_id="someone-else")

    with pytest.raises(ZCodeRelayError, match="relay_login_mismatch"):
        relay.load_relay_v2_login(tmp_path)


@posix_store
@pytest.mark.parametrize(
    "device, expected",
    [
        ({"deviceSid": DEVICE_SID, "userId": "user-fixture", "endpointOrigin": "https://evil.invalid"},
         "relay_origin_unsupported"),
        ({"deviceSid": "", "userId": "user-fixture", "endpointOrigin": "https://zcode.z.ai"},
         "relay_pair_incomplete"),
        ({"userId": "user-fixture", "endpointOrigin": "https://zcode.z.ai"},
         "relay_pair_incomplete"),
    ],
)
def test_login_validates_the_device_record(
    tmp_path: Path, device: dict[str, object], expected: str
) -> None:
    _write_store(tmp_path, device=device, seal=lambda plain: _v1(plain, tmp_path))

    with pytest.raises(ZCodeRelayError, match=expected):
        relay.load_relay_v2_login(tmp_path)


def test_os_key_is_unavailable_off_windows(tmp_path: Path) -> None:
    if sys.platform == "win32":
        pytest.skip("POSIX behaviour")
    with pytest.raises(ZCodeRelayError, match="credential_key_unavailable"):
        relay._load_credential_key(tmp_path / "credentials.json")


def test_env_sourced_store_is_reported_unsupported(tmp_path: Path) -> None:
    value = "enc:v2:env:" + "0" * 24 + ":a.b.c"
    with pytest.raises(ZCodeRelayError, match="credential_store_unsupported"):
        relay.decrypt_desktop_credential(value, tmp_path / "c.json", home=tmp_path)


# Token endpoint


class _TokenHandler(http.server.BaseHTTPRequestHandler):
    status = 200
    body: bytes = b""
    headers_seen: list[dict[str, str]] = []
    bodies_seen: list[bytes] = []

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length", "0"))
        type(self).bodies_seen.append(self.rfile.read(length))
        type(self).headers_seen.append({k.lower(): v for k, v in self.headers.items()})
        self.send_response(self.status)
        if self.status == 302:
            self.send_header("Location", "http://127.0.0.1:9/elsewhere")
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *_args: object) -> None:
        return None


@pytest.fixture
def token_server(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TokenHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    origin = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(relay, "RELAY_V2_ORIGINS", frozenset({origin}))
    _TokenHandler.headers_seen = []
    _TokenHandler.bodies_seen = []
    try:
        yield origin
    finally:
        server.shutdown()
        server.server_close()


def test_token_request_uses_the_desktop_jwt_as_terminal(token_server: str) -> None:
    _TokenHandler.status = 200
    _TokenHandler.body = json.dumps(
        {"code": 0, "msg": "ok", "data": {"token": TOKEN, "expires_in": 60}}
    ).encode()

    assert relay.request_relay_v2_token(token_server, "jwt-fixture") == TOKEN
    assert json.loads(_TokenHandler.bodies_seen[0]) == {"role": "terminal"}
    assert _TokenHandler.headers_seen[0]["authorization"] == "Bearer jwt-fixture"


@pytest.mark.parametrize(
    "status, body, expected",
    [
        (401, b"{}", "relay_login_rejected"),
        (503, b"{}", "relay_token_retryable_503"),
        (403, b"{}", "relay_token_rejected_403"),
        (302, b"", "relay_token_rejected_302"),
        (200, b'{"code": 1001, "msg": "no"}', "relay_token_schema_drift"),
        (200, b'{"code": 0, "msg": "ok", "data": {"token": "short"}}', "relay_token_schema_drift"),
        (200, b"not json", "relay_token_schema_drift"),
        (200, b'{"code": false, "msg": "ok", "data": {"token": "AAAAAAAAAAAAAAAAAAAAAw",'
              b' "expires_in": 60}}', "relay_token_schema_drift"),
        (200, b'{"code": 0, "msg": "ok", "data": {"token": "AAAAAAAAAAAAAAAAAAAAAw"}}',
         "relay_token_schema_drift"),
    ],
)
def test_token_request_failures_never_echo_upstream_text(
    token_server: str, status: int, body: bytes, expected: str
) -> None:
    _TokenHandler.status = status
    _TokenHandler.body = body

    with pytest.raises(ZCodeRelayError) as failure:
        relay.request_relay_v2_token(token_server, "jwt-fixture")
    assert failure.value.code == expected
    assert "jwt-fixture" not in str(failure.value)


def test_token_request_refuses_an_unlisted_origin() -> None:
    with pytest.raises(ZCodeRelayError, match="relay_origin_unsupported"):
        relay.request_relay_v2_token("https://evil.invalid", "jwt-fixture")


# Bridge wiring


@pytest.mark.parametrize("version", sorted(bridge.RELAY_V2_ZCODE_VERSIONS))
def test_bridge_uses_relay_v2_for_zcode_4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    from test_zcode_bridge import _config, _free_port

    config = _config(tmp_path, _free_port())
    config = bridge.BridgeConfig(**{**config.__dict__, "zcode_version": version})
    created: list[str] = []

    class Reached(Exception):
        pass

    class FakeTerminal:
        def __init__(self) -> None:
            created.append("v2")

        def set_payload_handler(self, _handler: object) -> None:
            return None

        def connect(self, _timeout: float, **_kwargs: object) -> None:
            raise Reached

        def close(self) -> None:
            return None

    def no_v1(*_args: object) -> object:
        raise AssertionError("relay V2 must not read the V1 pairing")

    monkeypatch.setattr(bridge, "RelayTerminalV2", FakeTerminal)
    monkeypatch.setattr(bridge, "load_persisted_relay_identity", no_v1)

    with pytest.raises(Reached):
        bridge._BridgeRelayController(config).start()
    assert created == ["v2"]
    assert version in bridge.SUPPORTED_ZCODE_VERSIONS


def test_bridge_keeps_relay_v1_for_zcode_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_zcode_bridge import _config, _free_port

    config = _config(tmp_path, _free_port())
    assert config.zcode_version == "0.16.5"
    monkeypatch.setattr(
        bridge,
        "load_persisted_relay_identity",
        lambda: (_ for _ in ()).throw(ZCodeRelayError("relay_pair_migrated")),
    )

    with pytest.raises(ZCodeRelayError, match="relay_pair_migrated"):
        bridge._BridgeRelayController(config).start()


# Controller against a fake Desktop: Desktop 4.x opens a fresh acknowledged protocol for every
# workspace-bridge-open and keeps a pending invalidation for a previous terminal's bridge.


class FakeDesktop:
    """Desktop's side of the relay for every terminal the controller creates."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self.bridges: list[relay.AcknowledgedRelayProtocol] = []
        self.calls: list[str] = []
        self.terminals: list[FakeDesktopTerminal] = []
        self.pending_invalidation: dict[str, object] | None = None
        self.login_identity: tuple[str, ...] = ("https://zcode.z.ai", "user", DEVICE_SID, MID)

    def terminal(self) -> FakeDesktopTerminal:
        terminal = FakeDesktopTerminal(self)
        self.terminals.append(terminal)
        return terminal


class FakeDesktopTerminal:
    def __init__(self, desktop: FakeDesktop) -> None:
        self.desktop = desktop
        self.login_identity = desktop.login_identity
        self.handler: Callable[[object], None] | None = None
        self.failure: ZCodeRelayError | None = None
        self.closed = False
        self._failed = threading.Event()
        self._queue: list[object] = []
        self._ready = threading.Condition()
        self._worker = threading.Thread(target=self._deliver, daemon=True)
        self._worker.start()
        self.protocol: relay.AcknowledgedRelayProtocol | None = None

    # RelayTerminal interface
    @property
    def failed(self) -> bool:
        return self._failed.is_set()

    def set_payload_handler(self, handler: Callable[[object], None]) -> None:
        self.handler = handler

    def connect(
        self, timeout_seconds: float = 30.0, *, expected_identity: tuple[str, ...] | None = None
    ) -> None:
        if expected_identity is not None and expected_identity != self.login_identity:
            raise ZCodeRelayError("relay_identity_changed")
        if self.desktop.pending_invalidation is not None:
            self._push(self.desktop.pending_invalidation)
            self.desktop.pending_invalidation = None

    def wait_failed(self, timeout_seconds: float) -> bool:
        return self._failed.wait(timeout_seconds)

    def fail(self, error: ZCodeRelayError) -> None:
        if not self._failed.is_set():
            self.failure = error
            self._failed.set()

    def heartbeat(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True
        self._push(None)

    def send_payload(self, payload: Mapping[str, object]) -> None:
        if self.closed or self.failed:
            raise RelayClosedError("relay_io_error")
        kind = payload.get("zcode_type")
        if kind == "bootstrap-request":
            self._push({
                "zcode_type": "bootstrap-response", "requestId": payload["requestId"],
                "success": True,
                "result": {"workspaces": [{"kind": "local", "label": "w",
                                           "workspacePath": str(self.desktop.workspace)}]},
            })
        elif kind == "workspace-bridge-open":
            identity = RelayFrameIdentity(
                str(payload["bridgeSessionId"]), int(payload["bridgeGeneration"]),  # type: ignore[call-overload]
                str(payload["recoveryId"]),
            )
            # A fresh protocol, sequences from 1, as Desktop does for a new generation.
            protocol = relay.AcknowledgedRelayProtocol(identity, self._push)
            protocol.on_message(lambda data, p=protocol: self._answer(p, data))
            self.protocol = protocol
            self.desktop.bridges.append(protocol)
            self._push({
                "zcode_type": "workspace-bridge-ready", "requestId": payload["requestId"],
                **identity.to_wire(),
                "bridge": {"kind": "local", "workspacePath": str(self.desktop.workspace),
                           "workspaceKey": str(self.desktop.workspace), **identity.to_wire()},
            })
            protocol.send(relay.encode_message([200]))
        elif kind in {"rpc-frame", "rpc-frame-ack"}:
            assert self.protocol is not None
            if not self.protocol.accept(dict(payload)):
                raise AssertionError("Desktop rejected a frame")

    def _answer(self, protocol: relay.AcknowledgedRelayProtocol, data: bytes) -> None:
        header, arguments = relay.decode_message(data)
        assert isinstance(header, list) and header[0] == 100
        method = str(header[3])
        self.desktop.calls.append(method)
        result: object = {}
        if method == "helloConversationV4":
            result = {"protocolVersion": 3, "clientMode": "web-remote-replayable",
                      "deliveryProfile": "replayable"}
        elif method == "listTasks":
            result = []
        protocol.send(relay.encode_message([201, header[1]], result))

    def _push(self, payload: object) -> None:
        with self._ready:
            self._queue.append(payload)
            self._ready.notify()

    def _deliver(self) -> None:
        while True:
            with self._ready:
                while not self._queue:
                    self._ready.wait()
                payload = self._queue.pop(0)
            if payload is None:
                return
            if self.handler is not None and not self.closed:
                self.handler(payload)


def _v2_controller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, desktop: FakeDesktop
) -> bridge._BridgeRelayController:
    from test_zcode_bridge import _config, _free_port

    config = _config(tmp_path, _free_port())
    config = bridge.BridgeConfig(
        **{**config.__dict__, "zcode_version": "0.18.0", "workspace": tmp_path.resolve()}
    )
    monkeypatch.setattr(bridge, "RelayTerminalV2", desktop.terminal)
    return bridge._BridgeRelayController(config)


def test_controller_reconnect_opens_a_fresh_bridge_after_traffic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desktop = FakeDesktop(tmp_path.resolve())
    controller = _v2_controller(tmp_path, monkeypatch, desktop)
    generations: list[int] = []
    controller.add_generation_handler(generations.append)
    controller.start()
    try:
        # Advance both sequence directions before the relay drops.
        for _ in range(3):
            controller.call(controller.relay_generation, "zcode-task", "listTasks", {}, 5.0)
        first = controller.bridge_identity
        desktop.terminals[-1].fail(RelayClosedError("relay_io_error"))
        controller.monitor(1.0)

        assert controller.fatal is None
        assert controller.relay_generation == 2 and generations == [1, 2]
        assert controller.bridge_identity != first
        assert controller.call(2, "zcode-task", "listTasks", {}, 5.0) == []
        assert len(desktop.bridges) == 2
        assert desktop.terminals[0].closed
        assert desktop.calls.count("initializeConversationV4") == 2
    finally:
        controller.close()


def test_previous_bridge_invalidation_does_not_kill_the_next_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desktop = FakeDesktop(tmp_path.resolve())
    desktop.pending_invalidation = {
        "zcode_type": "bridge-degraded", "bridgeSessionId": "agenttools-previous",
        "bridgeGeneration": 1, "recoveryId": "agenttools-previous-recovery",
        "reason": "terminal-owner-ended",
    }
    controller = _v2_controller(tmp_path, monkeypatch, desktop)
    controller.start()
    try:
        assert controller.fatal is None
        assert controller.last_code == "ready"
    finally:
        controller.close()


def test_desktop_stopping_remote_control_is_a_reconnect_not_a_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desktop = FakeDesktop(tmp_path.resolve())
    controller = _v2_controller(tmp_path, monkeypatch, desktop)
    controller.start()
    try:
        terminal = desktop.terminals[-1]
        terminal._push({"zcode_type": "app-error", "reason": "desktop-disconnected",
                        "error": "fixture"})
        assert terminal.wait_failed(5.0)
        assert terminal.failure is not None and terminal.failure.code == "relay_desktop_offline"
        assert controller.fatal is None
    finally:
        controller.close()


def test_reconnect_to_another_account_or_device_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desktop = FakeDesktop(tmp_path.resolve())
    controller = _v2_controller(tmp_path, monkeypatch, desktop)
    controller.start()
    try:
        desktop.login_identity = ("https://zcode.z.ai", "someone-else", DEVICE_SID, MID)
        desktop.terminals[-1].fail(RelayClosedError("relay_io_error"))
        controller.monitor(1.0)
        assert controller.fatal is not None
        assert controller.fatal.code == "relay_identity_changed"
    finally:
        controller.close()


def test_startup_retries_while_desktop_restores_remote_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desktop = FakeDesktop(tmp_path.resolve())
    controller = _v2_controller(tmp_path, monkeypatch, desktop)
    attempts: list[int] = []
    real = desktop.terminal

    def flaky() -> FakeDesktopTerminal:
        terminal = real()
        attempts.append(1)
        if len(attempts) < 3:
            def offline(timeout_seconds: float = 30.0, **_kwargs: object) -> None:
                raise RelayClosedError("relay_desktop_offline")
            terminal.connect = offline  # type: ignore[method-assign]
        return terminal

    monkeypatch.setattr(bridge, "RelayTerminalV2", flaky)
    monkeypatch.setattr(bridge.time, "sleep", lambda _delay: None)
    controller.start()
    try:
        assert len(attempts) == 3 and controller.last_code == "ready"
    finally:
        controller.close()


def test_startup_does_not_retry_a_credential_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desktop = FakeDesktop(tmp_path.resolve())
    controller = _v2_controller(tmp_path, monkeypatch, desktop)
    attempts: list[int] = []

    def locked() -> FakeDesktopTerminal:
        terminal = FakeDesktopTerminal(desktop)
        attempts.append(1)

        def unavailable(timeout_seconds: float = 30.0, **_kwargs: object) -> None:
            raise ZCodeRelayError("credential_key_unavailable")
        terminal.connect = unavailable  # type: ignore[method-assign]
        return terminal

    monkeypatch.setattr(bridge, "RelayTerminalV2", locked)
    with pytest.raises(ZCodeRelayError, match="credential_key_unavailable"):
        controller.start()
    assert attempts == [1]


def test_kicked_during_an_operation_is_reported_at_once(
    tmp_path: Path,
) -> None:
    desktop = FakeDesktop(tmp_path)
    terminal = FakeDesktopTerminal(desktop)
    terminal.closed = False
    ops = relay.RelayOpClient(terminal)  # type: ignore[arg-type]
    terminal.send_payload = lambda _payload: None  # type: ignore[method-assign]
    kicked = RelayConflictError("relay_session_conflict")
    threading.Timer(0.2, lambda: terminal.fail(kicked)).start()
    started = time.monotonic()
    with pytest.raises(RelayConflictError):
        ops.request("bootstrap-request", timeout_seconds=30.0)
    assert time.monotonic() - started < 5.0


def test_heartbeat_fails_the_generation_when_the_relay_stops_answering() -> None:
    released = threading.Event()

    def script(server: FakeWs2Server, connection: WebSocketConnection) -> None:
        server.receive_json(connection)
        connection.send_json(_ack())
        released.wait(5.0)

    server = FakeWs2Server(script)
    terminal = _terminal(server, ack_timeout_seconds=0.2)
    try:
        terminal.connect(timeout_seconds=5.0)
        terminal.heartbeat()
        time.sleep(0.3)
        with pytest.raises(RelayClosedError, match="relay_heartbeat_timeout"):
            terminal.heartbeat()
        assert terminal.wait_failed(1.0)
        assert terminal.failure is not None
        assert terminal.failure.code == "relay_heartbeat_timeout"
    finally:
        released.set()
        terminal.close()
        server.close()


def test_a_payload_handler_bug_still_fails_the_generation() -> None:
    def script(server: FakeWs2Server, connection: WebSocketConnection) -> None:
        server.receive_json(connection)
        connection.send_json(_ack())
        connection.send_json({"type": "data", "payload": {"zcode_type": "x"}})
        time.sleep(0.5)

    server = FakeWs2Server(script)
    terminal = _terminal(server)

    def broken(_payload: object) -> None:
        raise TypeError("fixture")

    terminal.set_payload_handler(broken)
    try:
        terminal.connect(timeout_seconds=5.0)
        assert terminal.wait_failed(5.0)
        assert terminal.failure is not None
        assert terminal.failure.code == "relay_receiver_failed"
    finally:
        terminal.close()
        server.close()


def test_a_tampered_ciphertext_is_a_typed_decrypt_failure(tmp_path: Path) -> None:
    value = _v2os("secret")
    tampered = value[:-2] + ("AA" if not value.endswith("AA") else "BB")
    with pytest.raises(ZCodeRelayError, match="credential_decrypt_failed"):
        relay.decrypt_desktop_credential(
            tampered, tmp_path / "c.json", home=tmp_path, load_key=lambda _path: OS_KEY
        )


@posix_store
def test_login_refuses_an_unknown_provider(tmp_path: Path) -> None:
    root = tmp_path / ".zcode" / "v2"
    _write_store(tmp_path, seal=lambda plain: _v1(plain, tmp_path))
    credentials = json.loads((root / "credentials.json").read_text())
    credentials["oauth:active_provider"] = _v1("github", tmp_path)
    (root / "credentials.json").write_text(json.dumps(credentials))

    with pytest.raises(ZCodeRelayError, match="relay_login_missing"):
        relay.load_relay_v2_login(tmp_path)


def test_frames_of_a_previous_bridge_are_dropped_not_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desktop = FakeDesktop(tmp_path.resolve())
    controller = _v2_controller(tmp_path, monkeypatch, desktop)
    controller.start()
    try:
        old = controller.bridge_identity
        assert old is not None
        desktop.terminals[-1].fail(RelayClosedError("relay_io_error"))
        real = desktop.terminal

        def flushing() -> FakeDesktopTerminal:
            terminal = real()
            # Desktop flushes 20 retained frames of the previous bridge at the new terminal, as
            # soon as it pairs (the handler is installed by then).
            connect = terminal.connect

            def connect_and_flush(timeout_seconds: float = 30.0, **kwargs: object) -> None:
                connect(timeout_seconds, **kwargs)  # type: ignore[arg-type]
                for sequence in range(1, 21):
                    terminal._push({"zcode_type": "rpc-frame", **old.to_wire(), "seq": sequence})

            terminal.connect = connect_and_flush  # type: ignore[method-assign]
            return terminal

        monkeypatch.setattr(bridge, "RelayTerminalV2", flushing)
        controller.monitor(1.0)
        assert controller.fatal is None
        assert controller.relay_generation == 2
    finally:
        controller.close()


def test_a_pending_call_expiring_during_reconnect_does_not_kill_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desktop = FakeDesktop(tmp_path.resolve())
    controller = _v2_controller(tmp_path, monkeypatch, desktop)
    controller.start()
    try:
        rpc = controller.rpc
        assert rpc is not None
        terminal = desktop.terminals[-1]
        # A call in flight when the relay drops: Desktop never answers it.
        terminal._answer = lambda _protocol, _data: None  # type: ignore[method-assign]
        outcome: list[BaseException] = []

        def pending_call() -> None:
            try:
                rpc.call("zcode-task", "createTask", {}, 30.0)
            except BaseException as exc:
                outcome.append(exc)

        caller = threading.Thread(target=pending_call)
        caller.start()
        time.sleep(0.2)
        terminal.fail(RelayClosedError("relay_io_error"))
        offline: list[int] = []

        def down() -> FakeDesktopTerminal:
            fake = FakeDesktopTerminal(desktop)
            offline.append(1)

            def refuse(timeout_seconds: float = 30.0, **_kwargs: object) -> None:
                raise RelayClosedError("relay_desktop_offline")
            fake.connect = refuse  # type: ignore[method-assign]
            return fake

        monkeypatch.setattr(bridge, "RelayTerminalV2", down)
        controller.monitor(1.0)
        caller.join(5.0)
        assert offline and controller.fatal is None and controller.rpc is None
        # The in-flight call ended with an unknown outcome at once, and the retired carrier
        # cannot fail the controller.
        codes = [getattr(exc, "code", None) for exc in outcome]
        assert codes == ["channel_request_outcome_unknown"]
        assert controller.fatal is None
        monkeypatch.setattr(bridge, "RelayTerminalV2", desktop.terminal)
        controller._next_reconnect_at = 0.0
        controller.monitor(1.0)
        assert controller.fatal is None and controller.relay_generation == 2
    finally:
        controller.close()


def test_kicked_during_rpc_setup_is_a_session_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desktop = FakeDesktop(tmp_path.resolve())
    controller = _v2_controller(tmp_path, monkeypatch, desktop)
    real = desktop.terminal

    def kicked_at_hello() -> FakeDesktopTerminal:
        terminal = real()
        original = terminal._answer

        def answer(protocol: relay.AcknowledgedRelayProtocol, data: bytes) -> None:
            header, _arguments = relay.decode_message(data)
            if isinstance(header, list) and header[3] == "helloConversationV4":
                terminal.fail(RelayConflictError("relay_session_conflict"))
                return
            original(protocol, data)

        terminal._answer = answer  # type: ignore[method-assign]
        return terminal

    monkeypatch.setattr(bridge, "RelayTerminalV2", kicked_at_hello)
    started = time.monotonic()
    with pytest.raises(RelayConflictError):
        controller.start()
    assert time.monotonic() - started < 5.0
    controller.close()


def test_an_authenticated_socket_gets_the_idle_timeout_not_the_handshake_one() -> None:
    released = threading.Event()

    def script(server: FakeWs2Server, connection: WebSocketConnection) -> None:
        server.receive_json(connection)
        connection.send_json(_ack())
        released.wait(5.0)

    server = FakeWs2Server(script)
    terminal = _terminal(server)
    try:
        terminal.connect(timeout_seconds=2.0)
        assert terminal._connection is not None
        connection = terminal._connection
        assert connection._transport.gettimeout() == relay.ESTABLISHED_IO_TIMEOUT_SECONDS
        assert connection._idle_limit == relay.ESTABLISHED_RECEIVE_TIMEOUT_SECONDS
    finally:
        released.set()
        terminal.close()
        server.close()


# Store ACLs: a read-only grant for another SID (Codex's sandbox group on ~/.zcode) is accepted for
# the V2 store; anything that can write, delete, or take ownership is refused.
OWNER = "S-1-5-21-1-2-3-1001"
ALLOWED = {OWNER, "S-1-5-18", "S-1-5-32-544"}
SANDBOX = "S-1-5-21-1-2-3-1009"
FULL = 0x001F01FF


@pytest.mark.parametrize("mask", [0x001200A9, 0x00120089, 0x80000000, 0xA0000000])
@pytest.mark.parametrize("sid", [SANDBOX, "S-1-5-21-9-9-9-4242"])
def test_v2_store_accepts_read_only_grants_for_other_sids(mask: int, sid: str) -> None:
    aces = [(0, FULL, OWNER), (0, FULL, "S-1-5-18"), (0, mask, sid)]
    relay._check_pairing_grants(aces, ALLOWED, allow_read_grants=True)


@pytest.mark.parametrize(
    "mask",
    [
        0x00120116 | 0x001200A9,  # W
        0x001301BF,  # M (includes DELETE)
        FULL,  # F
        0x001200A9 | 0x00080000,  # RX + WRITE_OWNER
        0x001200A9 | 0x00040000,  # RX + WRITE_DAC
        0x001200A9 | 0x00010000,  # RX + DELETE
        0x10000000,  # GENERIC_ALL
        0x40000000,  # GENERIC_WRITE
        0x001200A9 | 0x00000004,  # RX + FILE_APPEND_DATA
    ],
)
def test_v2_store_refuses_any_writing_grant_for_other_sids(mask: int) -> None:
    with pytest.raises(OSError, match="broad grant"):
        relay._check_pairing_grants(
            [(0, FULL, OWNER), (0, mask, SANDBOX)], ALLOWED, allow_read_grants=True
        )


def test_v1_pairing_still_refuses_even_a_read_grant() -> None:
    with pytest.raises(OSError, match="broad grant"):
        relay._check_pairing_grants(
            [(0, FULL, OWNER), (0, 0x001200A9, SANDBOX)], ALLOWED, allow_read_grants=False
        )


def test_owner_system_and_administrators_keep_full_access() -> None:
    relay._check_pairing_grants(
        [(0, FULL, sid) for sid in sorted(ALLOWED)], ALLOWED, allow_read_grants=False
    )


def test_non_allow_ace_types_are_refused() -> None:
    with pytest.raises(OSError, match="unsupported grant"):
        relay._check_pairing_grants([(5, 0x001200A9, SANDBOX)], ALLOWED, allow_read_grants=True)


def test_only_the_v2_loader_admits_read_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, bool]] = []

    def record(path: Path, _maximum: int, *, allow_read_grants: bool = False,
               readers: list[bool] | None = None) -> object:
        seen.append((path.name, allow_read_grants))
        return {}

    monkeypatch.setattr(relay, "_stable_json_file", record)
    with pytest.raises(ZCodeRelayError):
        relay.load_relay_v2_login(tmp_path)
    v2 = list(seen)
    seen.clear()
    with pytest.raises(ZCodeRelayError):
        relay.load_persisted_relay_identity(tmp_path)
    assert v2 == [
        ("setting.json", True), ("credentials.json", True), ("telemetry-state.json", True)
    ]
    assert seen == [
        ("setting.json", False), ("credentials.json", False), ("telemetry-state.json", False)
    ]


@posix_store
@pytest.mark.parametrize(
    "seal, expected",
    [
        (_v2os, None),
        (lambda plain: plain, "credential_store_exposed"),
        (None, "credential_store_exposed"),  # legacy enc:v1
    ],
)
def test_a_store_with_readers_must_hold_only_os_sealed_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seal: object, expected: str | None
) -> None:
    sealer = seal if seal is not None else (lambda plain: _v1(plain, tmp_path))
    _write_store(tmp_path, seal=sealer)  # type: ignore[arg-type]
    # Another SID holds a read grant on credentials.json (only).
    monkeypatch.setattr(
        relay, "_verify_pairing_permissions",
        lambda path, _metadata, **_kwargs: path.name == "credentials.json",
    )
    if expected is None:
        login = relay.load_relay_v2_login(tmp_path, load_key=lambda _path: OS_KEY)
        assert login.jwt == "header.payload.signature"
    else:
        with pytest.raises(ZCodeRelayError, match=expected):
            relay.load_relay_v2_login(tmp_path, load_key=lambda _path: OS_KEY)


@posix_store
def test_a_mixed_store_with_readers_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_store(tmp_path, seal=_v2os)
    root = tmp_path / ".zcode" / "v2"
    credentials = json.loads((root / "credentials.json").read_text())
    credentials["zcodejwttoken"] = _v1("header.payload.signature", tmp_path)
    (root / "credentials.json").write_text(json.dumps(credentials))
    monkeypatch.setattr(
        relay, "_verify_pairing_permissions",
        lambda path, _metadata, **_kwargs: path.name == "credentials.json",
    )
    with pytest.raises(ZCodeRelayError, match="credential_store_exposed"):
        relay.load_relay_v2_login(tmp_path, load_key=lambda _path: OS_KEY)


def test_read_grant_detection_is_reported() -> None:
    assert relay._check_pairing_grants(
        [(0, FULL, OWNER), (0, 0x001200A9, SANDBOX)], ALLOWED, allow_read_grants=True
    )
    assert not relay._check_pairing_grants([(0, FULL, OWNER)], ALLOWED, allow_read_grants=True)
