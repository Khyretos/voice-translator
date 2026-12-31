"""One session from the inside: engines, translating and the watchdog."""

import json
import threading
import time

import numpy as np
import pytest
import test_web
import vosk_models
from audio_input import level_of
from test_problems import server  # noqa: F401
from test_web import boot, fresh, owner, registry  # noqa: F401
from translators import TranslationService


@pytest.fixture
def app(owner):  # noqa: F811
    boot(owner)
    return registry.SESSION_APPS["main"]


def until(what, seconds=3):
    end = time.time() + seconds
    while time.time() < end:
        if what():
            return True
        time.sleep(0.01)
    return False


class _Vosk:
    """Hears "hello" in the block that starts with 1, a sentence end in one that starts with 2."""

    def AcceptWaveform(self, pcm):
        self.first = pcm[0]
        return self.first in (1, 2)

    def Result(self):
        return json.dumps({"text": "hello" if self.first == 1 else ""})

    def PartialResult(self):
        return json.dumps({"partial": ""})


def test_vosk_keeps_no_silence(app):
    app.recognizer, app.vad = _Vosk(), app.make_vad()
    app._feed_vosk(b"\0" * 960)
    app._feed_vosk(b"\2" * 960)  # nothing was said
    app._feed_vosk(b"\1" * 960)
    assert until(lambda: app.transcript.rev)
    assert app.transcript.since(0)[0]["text"] == "hello"
    assert not app._utterance
    for _ in range(1100):
        app._feed_vosk(b"\0" * 960)
    assert len(app._utterance) <= 30 * 32000
    app.recognizer = app.vad = None


def test_a_model_is_shared_and_let_go(monkeypatch):
    made = []
    monkeypatch.setattr(
        vosk_models, "Model", lambda path: made.append(path) or object()
    )
    a, b = vosk_models.acquire("x"), vosk_models.acquire("x")
    assert a is b and made == ["x"]
    vosk_models.release("x")
    assert vosk_models.acquire("x") is a
    vosk_models.release("x")
    vosk_models.release("x")
    vosk_models.release("x")  # once too often does nothing
    assert vosk_models.acquire("x") is not a
    vosk_models.release("x")


def test_the_translators_connection_is_kept(app, server):  # noqa: F811
    app.settings.update(
        {"translation_mode": "ai", "ai_server": "own", "ai_host": server.url}
    )
    app.translation.translate("one")
    first = app.translation._clients["ai"][1]
    app.translation.translate("two")
    assert app.translation._clients["ai"][1] is first
    # Another key: from the next sentence on.
    app.settings["ai_api_key"] = "new"
    app.translation.translate("three")
    assert app.translation._clients["ai"][1] is not first
    assert server.keys == [None, None, "Bearer new"]


def test_only_the_newest_line_is_translated_when_it_is_slow(app, monkeypatch):
    started, go = threading.Event(), threading.Event()
    asked = []

    def slow(text, audio=None):
        asked.append(text)
        started.set()
        go.wait(3)
        return text.upper()

    monkeypatch.setattr(app.translation, "translate", slow)
    app.settings["enable_translation"] = True
    app._caption("final", "one", None, None)
    assert started.wait(3)
    app._caption("final", "two", None, None)
    app._caption("final", "three", None, None)
    go.set()
    assert until(lambda: app.captions()["translated"] == "THREE")
    assert asked == ["one", "three"]
    assert until(lambda: not app.translation.busy)


def test_at_reading_speed_text_and_translation_come_together(app, monkeypatch):
    monkeypatch.setattr(
        app.translation, "translate", lambda text, audio=None: text.upper()
    )
    app.settings.update({"enable_translation": True, "subtitle_mode": "buffered"})
    app.apply_subtitle_settings()
    app._caption("final", "one", None, None)
    assert until(lambda: app.captions()["recognized"])
    assert app.captions()["translated"] == "ONE"


@pytest.mark.parametrize(
    "source, heard, stops",
    [
        ("hardware", 1, False),
        ("hardware", 5, True),
        ("browser_mic", 5, False),
        ("browser_mic", 9, True),
        ("browser_mic", None, False),
        ("discord", 500, False),
    ],
)
def test_the_watchdog(app, monkeypatch, source, heard, stops):
    stopped = []
    monkeypatch.setattr(
        app, "stop_recognition", lambda reason=None: stopped.append(reason)
    )
    app.is_running, app.source = True, source
    app._started_at = time.time() - 20
    app._last_audio_at = time.time() - heard if heard else 0.0
    app.check_audio_watchdog()
    app.is_running = False
    assert bool(stopped) is stops


def test_the_watchdog_restarts_recognizing(app):
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    app.is_running, app.source, app.process_thread = True, "discord", dead
    app.check_audio_watchdog()
    assert app.process_thread is not dead and app.process_thread.is_alive()
    app.is_running = False


def test_level_is_the_loudest_10_ms():
    sound = np.zeros(480, dtype=np.int16)
    sound[160:320] = 16384
    assert level_of(sound.tobytes()) == pytest.approx(0.5)
    assert level_of(b"") == 0


def test_a_prompt_may_hold_braces_and_nothing_else_is_filled_in(app):
    service = TranslationService(
        {"ai_translation_prompt_template": '{"to": {target_lang}} {text:>9} {text}'},
        app.logger,
    )
    assert (
        service._build_ai_prompt("{source_lang}", "en", "nl")
        == '{"to": nl} {text:>9} {source_lang}'
    )


assert test_web  # its stand-ins for sound and Vosk have to be there first
