"""
Tests for web.py and the session rules in sessions.py and registry.py, through the real web
app: what a visitor can see and do on an open site, and what only the owner can.
"""

import json
import os
import sys
import time
import types

import pytest

# The app imports these at the top; a test machine may not have them.
for name, stand_in in {
    "sounddevice": {"query_devices": lambda *a, **k: [], "PortAudioError": Exception,
                    "RawInputStream": object, "InputStream": object, "check_input_settings": lambda **k: None},
    "vosk": {"Model": object, "KaldiRecognizer": object, "SetLogLevel": lambda n: None},
}.items():
    try:
        __import__(name)
    except (ImportError, OSError):
        module = types.ModuleType(name)
        module.__dict__.update(stand_in)
        sys.modules[name] = module

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

import registry  # noqa: E402
import sessions  # noqa: E402
import settings_schema  # noqa: E402
import settings_store  # noqa: E402
import web  # noqa: E402
from access import Policy, Rate  # noqa: E402

OWNER_KEY = "correct horse battery"
SECRET = "sk-the-owners-own-key"
ADDRESS = "http://whisper.internal.example:8000/v1"


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings_store, "SETTINGS_DIR", tmp_path / "settings")
    monkeypatch.setattr(settings_store, "SETTINGS_FILE", tmp_path / "legacy.json")
    (tmp_path / "settings").mkdir()
    (tmp_path / "settings" / "main.json").write_text(json.dumps({
        "recognition_engine": "whisper", "whisper_host": ADDRESS, "whisper_api_key": SECRET,
        "discord_bot_token": SECRET, "popout_id": "mystream",
    }))
    for name in ("_new_sessions", "_changes", "_starts", "_key_tries", "_outside_checks", "_unknown_popouts"):
        monkeypatch.setattr(web, name, Rate(per_minute=6000, burst=1000))
    monkeypatch.setattr(registry.POLICY, "public", True)
    monkeypatch.setattr(registry.POLICY, "owner_key", OWNER_KEY)
    yield
    for slug in list(registry.SESSION_APPS):
        sessions.close_session(slug)


@pytest.fixture
def client():
    return TestClient(web.create_app())


@pytest.fixture
def owner():
    c = TestClient(web.create_app())
    assert c.post("/api/owner", json={"key": OWNER_KEY}).status_code == 200
    return c


def boot(client, session=""):
    r = client.get("/api/boot", params={"session": session})
    assert r.status_code == 200, r.text
    return r.json()


def test_the_page_opens_with_a_strict_policy(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "script-src 'self';" in r.headers["content-security-policy"]


class TestVisitor:
    def test_each_gets_their_own_session(self, client):
        a, b = boot(client), boot(client)
        assert a["session"] != b["session"]
        assert "main" not in (a["session"], b["session"])
        assert a["visitor"] and not a["owner"]

    def test_is_never_told_the_keys_or_addresses(self, client):
        text = json.dumps(boot(client))
        assert SECRET not in text
        assert "whisper.internal.example" not in text

    def test_still_gets_to_use_the_sites_server(self, client):
        slug = boot(client)["session"]
        app = registry.SESSION_APPS[slug]
        assert app.settings["whisper_server"] == "site"
        assert app.settings["whisper_api_key"] == ""
        assert app.effective_settings()["whisper_host"] == ADDRESS
        assert app.effective_settings()["whisper_api_key"] == SECRET

    def test_coming_back_keeps_the_settings(self, client):
        """Also for somebody who never changes anything."""
        slug = boot(client)["session"]
        settings_store._write_settings(slug, registry.SESSION_APPS[slug].settings)
        file = settings_store._settings_path(slug)

        def weeks_later():
            old = time.time() - 40 * 86400
            os.utime(file, (old, old))

        sessions.close_session(slug)
        weeks_later()
        boot(client, slug)
        settings_store.forget_old_visitors(30, keep=set())
        assert file.exists()
        weeks_later()  # open all that time, and closed just now
        sessions.close_session(slug)
        settings_store.forget_old_visitors(30, keep=set())
        assert file.exists()
        weeks_later()
        settings_store.forget_old_visitors(30, keep=set())
        assert not file.exists()

    @pytest.mark.parametrize("what", ["state", "log"])
    def test_cannot_read_the_main_session(self, client, what):
        assert client.get(f"/api/session/main/{what}").status_code == 403

    @pytest.mark.parametrize("what", ["settings", "start", "stop", "reset", "close", "clear", "popout", "check"])
    def test_cannot_touch_the_main_session(self, client, what):
        assert client.post(f"/api/session/main/{what}", json={}).status_code == 403

    def test_cannot_open_an_older_named_session(self, client, tmp_path):
        (tmp_path / "settings" / "khyretos.json").write_text("{}")
        assert client.get("/api/boot", params={"session": "khyretos"}).status_code == 403

    def test_cannot_send_sound_to_the_main_session(self, client):
        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws/main"):
            pass

    def test_cannot_see_who_else_is_here(self, client):
        assert client.get("/api/sessions").status_code == 403

    def test_cannot_use_the_servers_sound_card(self, client):
        slug = boot(client)["session"]
        r = client.post(f"/api/session/{slug}/settings", json={"audio_mode": "hardware", "microphone": 1}).json()
        assert set(r["refused"]) == {"audio_mode", "microphone"}
        assert registry.SESSION_APPS[slug].settings["audio_mode"] == "browser_mic"
        assert client.post(f"/api/session/{slug}/test-mic", json={"on": True}).status_code == 403

    def test_cannot_reach_the_home_network(self, client):
        slug = boot(client)["session"]
        client.post(f"/api/session/{slug}/settings",
                    json={"whisper_server": "own", "whisper_host": "http://127.0.0.1:1"})
        app = registry.SESSION_APPS[slug]
        assert type(app.http_for("whisper").get_adapter("http://x")).__name__ == "_PublicOnly"
        message = client.post(f"/api/session/{slug}/check", json={"what": "whisper"}).json()["message"]
        assert "Can't reach" in message

    def test_a_saved_key_only_goes_to_the_address_it_was_saved_with(self, client, monkeypatch):
        slug = boot(client)["session"]
        app = registry.SESSION_APPS[slug]
        sent = []

        class Http:
            def __init__(self):
                self.headers = {}

            def get(self, url, **_):
                sent.append((url, self.headers.get("Authorization")))
                return types.SimpleNamespace(status_code=200, close=lambda: None)

        monkeypatch.setattr(app, "http_for", lambda service: Http())
        change = lambda **s: client.post(f"/api/session/{slug}/settings", json=s).json()  # noqa: E731
        check = lambda: client.post(f"/api/session/{slug}/check", json={"what": "whisper"})  # noqa: E731
        change(whisper_server="own", whisper_host="https://mine.example", whisper_api_key="my-key")
        check()
        assert sent.pop() == ("https://mine.example", "Bearer my-key")
        assert change(whisper_host="https://elsewhere.example")["forgotten"] == ["whisper_api_key"]
        check()
        assert sent.pop() == ("https://elsewhere.example", None)

    def test_can_be_followed_from_obs_only_with_the_address(self, client):
        assert client.get("/popout/mystream").status_code == 200
        assert client.get("/popout/guess").status_code == 404
        assert SECRET not in client.get("/popout/mystream").text


class TestSomebodyElse:
    """One visitor and the session of another, whose name they know."""

    @pytest.fixture
    def theirs(self, client):
        slug = boot(client)["session"]
        client.post(f"/api/session/{slug}/settings", json={"whisper_api_key": "their-own-key"})
        return slug

    @pytest.fixture(params=["a visitor", "no cookies at all", "a made-up cookie"])
    def stranger(self, request):
        c = TestClient(web.create_app())
        if request.param == "a visitor":
            boot(c)
        elif request.param == "a made-up cookie":
            c.cookies.set("vt_visitor", "x")
        return c

    def test_cannot_open_it(self, stranger, theirs):
        assert stranger.get("/api/boot", params={"session": theirs}).status_code == 403

    @pytest.mark.parametrize("what", ["state", "log"])
    def test_cannot_read_it(self, stranger, theirs, what):
        assert stranger.get(f"/api/session/{theirs}/{what}").status_code == 403

    @pytest.mark.parametrize(
        "what", ["settings", "start", "stop", "reset", "close", "clear", "popout", "check", "test-mic"])
    def test_cannot_touch_it(self, stranger, theirs, what):
        r = stranger.post(f"/api/session/{theirs}/{what}", json={"what": "whisper", "whisper_host": "https://x.example"})
        assert r.status_code == 403
        assert theirs in registry.SESSION_APPS
        assert registry.SESSION_APPS[theirs].settings["whisper_api_key"] == "their-own-key"

    def test_cannot_send_sound_to_it(self, stranger, theirs):
        with pytest.raises(WebSocketDisconnect), stranger.websocket_connect(f"/ws/{theirs}"):
            pass

    def test_nor_after_a_restart(self, stranger, client, theirs):
        settings_store._write_settings(theirs, registry.SESSION_APPS[theirs].settings)
        sessions.close_session(theirs)
        assert stranger.get("/api/boot", params={"session": theirs}).status_code == 403
        page = boot(client, theirs)
        assert page["session"] == theirs and page["saved_keys"] == ["whisper_api_key"]

    def test_the_key_is_not_shown_to_its_own_visitor(self, client, theirs):
        assert "their-own-key" not in json.dumps(boot(client, theirs))
        r = client.post(f"/api/session/{theirs}/settings", json={"recognized_font_size": 40})
        assert "their-own-key" not in r.text and r.json()["saved_keys"] == ["whisper_api_key"]

    def test_the_owner_can(self, owner, theirs):
        assert boot(owner, theirs)["visitor"]


class TestLimits:
    def running(self, client, ip="8.8.8.8"):
        slug = boot(client)["session"]
        app = registry.SESSION_APPS[slug]
        app.ip = ip
        return app

    def test_places(self, client, monkeypatch):
        monkeypatch.setattr(registry.POLICY, "max_listeners", 2)
        monkeypatch.setattr(registry.POLICY, "max_listeners_per_ip", 0)
        apps = [self.running(client) for _ in range(3)]
        assert [registry.claim_place(a) is None for a in apps] == [True, True, False]
        apps[0].starting = False
        assert registry.claim_place(apps[2]) is None

    def test_places_for_one_address(self, client, monkeypatch):
        monkeypatch.setattr(registry.POLICY, "max_listeners", 10)
        monkeypatch.setattr(registry.POLICY, "max_listeners_per_ip", 1)
        a, b, c = self.running(client), self.running(client), self.running(client, "9.9.9.9")
        assert registry.claim_place(a) is None
        assert registry.claim_place(b) is not None
        assert registry.claim_place(c) is None

    def test_the_owner_always_has_a_place(self, client, owner, monkeypatch):
        monkeypatch.setattr(registry.POLICY, "max_listeners", 1)
        assert registry.claim_place(self.running(client)) is None
        boot(owner)
        assert registry.claim_place(registry.SESSION_APPS["main"]) is None

    def test_a_turn_ends(self, client, monkeypatch):
        monkeypatch.setattr(registry.POLICY, "max_minutes", 60)
        app = self.running(client)
        stopped = []
        monkeypatch.setattr(app, "stop_recognition", lambda reason=None: stopped.append(reason))
        app.is_running = True
        app.settings["audio_watchdog_seconds"] = 0
        app._started_at = time.time() - 59 * 60
        app.check_audio_watchdog()
        assert not stopped
        app._started_at = time.time() - 61 * 60
        app.check_audio_watchdog()
        app.is_running = False
        assert "60 minutes" in stopped[0]

    def test_the_sites_server_is_shared_out(self, client, owner):
        app = self.running(client)
        slots = registry.SITE_SLOTS["whisper"]
        taken = [slots.acquire(blocking=False) for _ in range(registry.POLICY.server_slots)]
        try:
            assert app.on_site_server("whisper", lambda: "text", wait=0) == ""
            boot(owner)
            assert registry.SESSION_APPS["main"].on_site_server("whisper", lambda: "text", wait=0) == "text"
        finally:
            for _ in filter(None, taken):
                slots.release()
        assert app.on_site_server("whisper", lambda: "text", wait=0) == "text"

    def test_sessions(self, client, monkeypatch):
        monkeypatch.setattr(registry.POLICY, "max_sessions", 1)
        boot(client)
        assert client.get("/api/boot").status_code == 503

    def test_new_sessions_per_minute(self, client, monkeypatch):
        monkeypatch.setattr(web, "_new_sessions", Rate(per_minute=1, burst=2))
        assert [client.get("/api/boot").status_code for _ in range(3)] == [200, 200, 429]

    def test_guessing_the_owner_key(self, client, monkeypatch):
        monkeypatch.setattr(web, "_key_tries", Rate(per_minute=1, burst=2))
        assert [client.post("/api/owner", json={"key": "x"}).status_code for _ in range(3)] == [403, 403, 429]

    def test_large_and_foreign_requests(self, client):
        slug = boot(client)["session"]
        url = f"/api/session/{slug}/settings"
        assert client.post(url, json={"ai_model": "x" * 70000}).status_code == 413
        assert client.post(url, data={"ai_model": "x"}).status_code == 415
        assert client.post(url, json=[1]).status_code == 400

    def test_other_sites_cannot_send_sound(self, client):
        slug = boot(client)["session"]
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(
            f"/ws/{slug}", headers={"origin": "https://elsewhere.example"}
        ):
            pass


class TestOwner:
    def test_opens_main_and_sees_everyone(self, client, owner):
        visitor = boot(client)["session"]
        assert boot(owner)["session"] == "main"
        names = {s["name"] for s in owner.get("/api/sessions").json()["sessions"]}
        assert {"main", visitor} <= names

    def test_is_told_a_key_is_saved_but_not_which(self, owner):
        page = boot(owner)
        assert "whisper_api_key" in page["saved_keys"]
        assert SECRET not in json.dumps(page)

    @pytest.mark.parametrize("address, key", settings_schema.KEY_OF_ADDRESS.items())
    def test_a_key_does_not_follow_to_another_address(self, owner, address, key):
        boot(owner)
        registry.SESSION_APPS["main"].settings[key] = SECRET
        r = owner.post("/api/session/main/settings", json={address: "https://other.example"}).json()
        assert r["forgotten"] == [key]
        assert registry.SESSION_APPS["main"].settings[key] == ""

    def test_every_key_field_is_hidden(self, owner):
        boot(owner)
        for key in settings_schema.SECRET_KEYS:
            registry.SESSION_APPS["main"].settings[key] = f"{SECRET}-{key}"
        answers = [owner.get("/api/boot"), owner.get("/api/session/main/state"), owner.get("/api/session/main/log"),
                   owner.get("/api/sessions"), owner.post("/api/session/main/settings", json={"vad_threshold": -20})]
        assert all(r.status_code == 200 and SECRET not in r.text for r in answers)
        assert set(answers[0].json()["saved_keys"]) == set(settings_schema.SECRET_KEYS)

    def test_every_key_is_tied_to_an_address(self):
        """A new key field needs a line in KEY_OF_ADDRESS. The Discord token only ever goes to Discord."""
        assert set(settings_schema.SECRET_KEYS) - set(settings_schema.KEY_OF_ADDRESS.values()) == {"discord_bot_token"}

    def test_a_wrong_key_changes_nothing(self, client):
        assert client.post("/api/owner", json={"key": "guess"}).status_code == 403
        assert client.get("/api/sessions").status_code == 403

    def test_can_leave_again(self, owner):
        owner.post("/api/owner", json={"leave": True})
        assert owner.get("/api/sessions").status_code == 403


def test_a_forgotten_setting_keeps_the_owners_side_shut(client, monkeypatch):
    """Started without any VT_ setting: visitors are visitors, and main stays private."""
    for name in ("VT_HOME", "VT_OWNER_KEY"):
        monkeypatch.delenv(name, raising=False)
    fresh = Policy()
    monkeypatch.setattr(registry.POLICY, "public", fresh.public)
    monkeypatch.setattr(registry.POLICY, "owner_key", fresh.owner_key)
    page = boot(client)
    assert page["visitor"] and not page["owner"] and page["session"] != "main"
    assert client.get("/api/boot", params={"session": "main"}).status_code == 403
    assert client.post("/api/session/main/settings", json={}).status_code == 403
    assert client.get("/api/sessions").status_code == 403
    assert client.post("/api/owner", json={"key": ""}).status_code == 403


class TestAtHome:
    """VT_HOME: everything as it always was."""

    @pytest.fixture(autouse=True)
    def home(self, monkeypatch):
        monkeypatch.setattr(registry.POLICY, "public", False)

    def test_opens_main(self, client):
        page = boot(client)
        assert page["session"] == "main"
        assert page["owner"] and not page["visitor"]

    def test_a_new_name_starts_from_main(self, client):
        page = boot(client, "stream")
        assert page["settings"]["whisper_host"] == ADDRESS
        assert page["popout"]["id"] != "mystream"

    def test_a_server_at_home_is_fine(self, client):
        boot(client)
        assert registry.SESSION_APPS["main"].http_for("whisper") is None


def test_captions_are_data_and_the_look_is_css(client):
    page = boot(client)
    app = registry.SESSION_APPS[page["session"]]
    state = f"/api/session/{page['session']}/state"
    app.subtitles.set_interim("<script>alert(1)</script>")
    first = client.get(state).json()
    assert first["recognized"] == "<script>alert(1)</script>" and "<script" not in first["look"]["css"]
    # The CSS comes once, and again when the look changes.
    key = first["look"]["key"]
    assert "css" not in client.get(state, params={"look": key}).json()["look"]
    client.post(f"/api/session/{page['session']}/settings", json={"recognized_font_size": 60})
    assert "60px" in client.get(state, params={"look": key}).json()["look"]["css"]


def test_the_popout_shows_the_same(client):
    page = boot(client)
    app = registry.SESSION_APPS[page["session"]]
    app.subtitles.set_interim("hello")
    popout = client.get(f"/popout/{page['popout']['id']}")
    assert "script-src 'self';" in popout.headers["content-security-policy"]
    assert "frame-ancestors" not in popout.headers["content-security-policy"]
    data = client.get(f"/popout_data/{page['popout']['id']}").json()
    state = client.get(f"/api/session/{page['session']}/state").json()
    assert data["recognized"] == "hello" and data["look"] == state["look"]
    assert data["style_key"]


def test_each_speaker_has_a_line(owner):
    boot(owner)
    app = registry.SESSION_APPS["main"]
    app.settings["audio_mode"] = "discord"
    app.speaker_board.set_info("7", "Ana")
    app._caption("final", "hola", None, "7")
    data = owner.get("/popout_data/mystream").json()
    assert [(r["name"], r["rec"]) for r in data["speakers"]] == [("Ana", "hola")]
    assert app.transcript.since(0)[-1]["who"] == "Ana"


def test_reset_brings_back_a_visitors_start(client):
    slug = boot(client)["session"]
    client.post(f"/api/session/{slug}/settings", json={"recognized_font_size": 100})
    page = client.post(f"/api/session/{slug}/reset", json={}).json()
    assert page["settings"]["recognized_font_size"] == 48
    assert page["settings"]["whisper_server"] == "site"


def test_own_popout_name(client):
    slug = boot(client)["session"]
    url = f"/api/session/{slug}/popout"
    assert client.post(url, json={"id": "my_show"}).json()["url"].endswith("/popout/my_show")
    assert client.get("/popout/my_show").status_code == 200
    assert client.post(url, json={"id": "mystream"}).status_code == 409
