"""A server that fails: said on the page, never in the captions. And servers from .env."""

import http.server
import json
import threading

import pytest
import requests
import test_web
from test_web import boot, client, fresh, owner, registry  # noqa: F401

from problems import explain
from recognizers import WhisperRecognizer
from settings_schema import server_from_env


@pytest.fixture
def server():
    """An AI, LibreTranslate and Whisper server that answers with `.status`."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.server.keys.append(self.headers.get("Authorization"))
            body = json.dumps({"choices": [{"message": {"content": "hola"}}], "translatedText": "hola",
                               "text": "hola"}).encode()
            self.send_response(self.server.status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    s.status, s.keys = 200, []
    s.url = f"http://127.0.0.1:{s.server_port}"
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()


@pytest.mark.parametrize("mode", ["ai", "libretranslate", "whisper"])
def test_a_refused_key_is_said_on_the_page_only(owner, server, mode):  # noqa: F811
    boot(owner)
    app = registry.SESSION_APPS["main"]
    service = "whisper_translate" if mode == "whisper" else mode
    app.settings.update({"translation_mode": mode, f"{service}_server": "own", f"{service}_host": server.url})
    state = lambda: owner.get("/api/session/main/state").json()  # noqa: E731
    server.status = 401
    assert app.translation.translate("hello", b"\0\0" * 1600) == ""
    assert state()["problem"]["part"] == "translation"
    assert "refuses the key" in state()["problem"]["text"]
    server.status = 200
    assert app.translation.translate("hello", b"\0\0" * 1600) == "hola"
    assert state()["problem"] is None


def test_speech_that_fails(owner, server):  # noqa: F811
    boot(owner)
    app = registry.SESSION_APPS["main"]
    app.settings["whisper_host"] = server.url
    server.status = 503
    whisper = WhisperRecognizer.from_settings(app.settings, "whisper", app.logger)
    assert app.whisper_transcribe(whisper, b"\0\0" * 1600, interim=False) == ""
    assert app.problems["speech"] == "The Whisper server answered with an error (503)."
    server.status = 200
    assert app.whisper_transcribe(whisper, b"\0\0" * 1600, interim=False) == "hola"
    assert not app.problems


@pytest.mark.parametrize("failure, words", [
    (403, "refuses the key"),
    (404, "address or model"),
    (requests.exceptions.ConnectTimeout(), "too slow"),
    (requests.exceptions.ConnectionError("http://10.0.0.1:9 refused"), "Can't reach"),
    (KeyError("choices"), "makes no sense"),
])
def test_explain_says_why_and_never_where(failure, words):
    text = explain("AI", failure)
    assert words in text and "10.0.0.1" not in text


class TestServersFromEnv:
    @pytest.fixture(autouse=True)
    def env(self, monkeypatch, fresh, server):  # noqa: F811
        monkeypatch.setenv("VT_AI_HOST", server.url)
        monkeypatch.setenv("VT_AI_KEY", "from-the-env")
        monkeypatch.setenv("VT_AI_MODEL", "some-model")

    def test_used_by_default_and_never_shown(self, owner, client, server):  # noqa: F811
        for who in (owner, client):
            page = boot(who)
            app = registry.SESSION_APPS[page["session"]]
            app.settings["translation_mode"] = "ai"
            assert page["settings"]["ai_server"] == "site"
            assert "from-the-env" not in json.dumps(page) and server.url not in json.dumps(page)
            assert app.translation.translate("hello") == "hola"
            assert server.keys.pop() == "Bearer from-the-env"
            assert app.settings["ai_api_key"] == ""

    def test_the_key_only_goes_to_its_own_address(self, owner, server):  # noqa: F811
        boot(owner)
        app = registry.SESSION_APPS["main"]
        owner.post("/api/session/main/settings", json={
            "translation_mode": "ai", "ai_server": "own", "ai_host": server.url + "/elsewhere"})
        app.translation.translate("hello")
        assert server.keys == [None]

    def test_its_own_request(self, owner, server, monkeypatch):  # noqa: F811
        monkeypatch.setenv("VT_AI_BODY", '{"model": "__MODEL__", "messages": [{"content": "__PROMPT__"}], "extra": 1}')
        boot(owner)
        service = registry.SESSION_APPS["main"].translation._client("ai", {
            **registry.SESSION_APPS["main"].effective_settings(), "translation_mode": "ai"})
        body = json.loads(service._build_ai_request_body("some-model", 'say "hi"'))
        assert body == {"model": "some-model", "messages": [{"content": 'say "hi"'}], "extra": 1}

    def test_no_address_means_no_server(self, monkeypatch):
        monkeypatch.delenv("VT_AI_HOST")
        assert server_from_env("ai") == {}
        assert server_from_env("whisper_translate") == {}


assert test_web  # its stand-ins for sound and Vosk have to be there first
