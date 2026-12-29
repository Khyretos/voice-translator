"""
The web side: the page, its small JSON API, the audio WebSocket and the popout
for OBS. Every call names its session; `_open()` decides whether this person
may use it (access.py).
"""

import asyncio
import hashlib
import json
import os
import re
import secrets
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
from access import (
    OWNER_COOKIE,
    OWNER_COOKIE_DAYS,
    VISITOR_COOKIE,
    Rate,
    client_ip,
    visitor_id,
)
from app_core import VoiceTranslatorApp
from audio_input import microphones
from captions import POPOUT_PAGE, fonts
from discord_source import bridge_available, check_bot, invite_url
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from recognizers import (
    _MOONSHINE_AVAILABLE,
    ARGOS_AVAILABLE,
    MOONSHINE_LANGUAGES,
)
from registry import (
    POLICY,
    SESSION_APPS,
    SESSION_LOCK,
    listeners,
    main_settings,
    models_for,
    servers_from_start,
    site_services,
    visitor_start,
)
from session import DEFAULT_SLUG, SessionSlugMiddleware, sanitize_slug
from sessions import (
    TooBusy,
    close_session,
    find_app_by_popout_id,
    get_or_create_app,
    loaded_popout,
    may_open,
    popout_id_in_use,
)
from settings_schema import (
    DEFAULTS,
    KEY_OF_ADDRESS,
    OWNER_KEYS,
    SECRET_KEYS,
    SERVICES,
    SYSTEM_FONTS,
    clean,
    describe,
)
from starlette.middleware.gzip import GZipMiddleware
from starlette.responses import Response
from translators import (
    DEFAULT_AI_PROMPT_TEMPLATE,
    DEFAULT_AI_REQUEST_BODY_TEMPLATE,
    DEFAULT_AI_RESPONSE_TEXT_PATH,
)

STATIC = Path(__file__).resolve().parent / "static"
MAX_BODY = 64 * 1024
AUDIO_BYTES_PER_SECOND = 32000  # 16 kHz, 16-bit, one channel

# These only take effect at the next Start; the page offers to restart.
_NEEDS_RESTART = {
    "recognition_engine",
    "audio_mode",
    "microphone",
    "vosk_model",
    "moonshine_language",
    "moonshine_cache_dir",
    "discord_bot_token",
    "discord_user_id",
    "whisper_server",
    "whisper_low_latency",
    *(k for k in SERVICES["whisper"]),
}

_new_sessions = Rate(per_minute=6, burst=12)
_changes = Rate(per_minute=600, burst=120)
_starts = Rate(per_minute=12, burst=12)
_key_tries = Rate(per_minute=3, burst=6)
_outside_checks = Rate(per_minute=6, burst=6)
_unknown_popouts = Rate(per_minute=60, burst=60)


def _is_owner(connection) -> bool:
    return POLICY.is_owner(connection.cookies)


def _give_cookie(request: Request, response: Response, name: str, value: str) -> None:
    """A cookie that scripts can't read and other sites can't send along."""
    proto = (
        (request.headers.get("x-forwarded-proto") or request.url.scheme)
        .split(",")[0]
        .strip()
    )
    response.set_cookie(
        name,
        value,
        max_age=OWNER_COOKIE_DAYS * 86400,
        httponly=True,
        samesite="strict",
        secure=proto == "https",
        path="/",
    )


def _open(connection, slug: str, who: str = "") -> VoiceTranslatorApp:
    """This person's session, made if it's new. Raises when they may not have it."""
    slug = sanitize_slug(slug)
    if not slug:
        raise HTTPException(404, "No such session.")
    owner = _is_owner(connection)
    who = who or visitor_id(connection.cookies)
    if not may_open(slug, owner, who):
        raise HTTPException(403, "This session is private.")
    ip = client_ip(connection)
    if not owner and slug not in SESSION_APPS and not _new_sessions.ok(ip):
        raise HTTPException(429, "Too many new sessions. Wait a minute.")
    try:
        return get_or_create_app(slug, visitor=not owner, ip=ip, visitor_id=who)
    except TooBusy:
        raise HTTPException(
            503, "It's too busy right now. Try again in a few minutes."
        ) from None


async def _body(request: Request) -> dict:
    """The JSON object sent along. Asking for JSON also keeps other sites' forms out."""
    if not request.headers.get("content-type", "").startswith("application/json"):
        raise HTTPException(415, "Send JSON.")
    if not _changes.ok(client_ip(request)):
        raise HTTPException(429, "Too many changes at once. Wait a moment.")
    raw = b""
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_BODY:
            raise HTTPException(413, "That's too much text.")
    try:
        data = json.loads(raw or b"{}")
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise HTTPException(400, "Not a JSON object.")
    return data


def _public_settings(app: VoiceTranslatorApp, owner: bool) -> dict:
    """The settings for the page. Keys and tokens never leave the server."""
    hidden = set(SECRET_KEYS) | (set() if owner else set(OWNER_KEYS))
    return {k: v for k, v in app.settings.items() if k in DEFAULTS and k not in hidden}


def _saved_keys(app: VoiceTranslatorApp) -> list[str]:
    return [k for k in SECRET_KEYS if app.settings.get(k)]


def _popout_url(request: Request, app: VoiceTranslatorApp) -> str:
    # The address the browser used, also behind a reverse proxy.
    headers = request.headers
    host = (
        (headers.get("x-forwarded-host") or headers.get("host") or "localhost")
        .split(",")[0]
        .strip()
    )
    proto = (
        (headers.get("x-forwarded-proto") or request.url.scheme).split(",")[0].strip()
    )
    return f"{proto}://{host}/popout/{app.popout_id}"


_argos_pairs: tuple[float, list] = (0.0, [])


def _argos() -> list[list[str]]:
    """Installed Argos pairs as [from, to]. Looked up at most once a minute."""
    global _argos_pairs
    if not ARGOS_AVAILABLE:
        return []
    at, pairs = _argos_pairs
    if time.monotonic() - at > 60 or not at:
        import argostranslate.translate as argos

        try:
            pairs = [
                [lang.code, tr.to_lang.code]
                for lang in argos.get_installed_languages()
                for tr in lang.translations_from
                if tr.to_lang.code != lang.code
            ]
        except Exception as exc:
            print(f"[WARNING] Could not list the Argos languages: {exc}")
            pairs = []
        _argos_pairs = (time.monotonic(), pairs)
    return pairs


def _choices(owner: bool) -> dict:
    return {
        "vosk_models": [list(m) for m in models_for(owner)],
        "microphones": [list(m) for m in microphones()] if owner else [],
        "moonshine_languages": [list(pair) for pair in MOONSHINE_LANGUAGES],
        "fonts": [[name, name] for name in SYSTEM_FONTS]
        + [[Path(file).stem, file] for file in fonts()],
        "argos_pairs": _argos(),
    }


def _everything(request: Request, app: VoiceTranslatorApp) -> dict:
    """All the page needs to draw itself."""
    owner = _is_owner(request)
    return {
        "session": app.slug,
        "public": POLICY.public,
        "owner": owner,
        "visitor": app.visitor,
        "settings": _public_settings(app, owner),
        "saved_keys": _saved_keys(app),
        "panel": describe(owner, site_services()),
        "choices": _choices(owner),
        "engines": {
            "vosk": True,
            "whisper": True,
            "moonshine": _MOONSHINE_AVAILABLE,
            "argos": ARGOS_AVAILABLE,
        },
        "placeholders": {
            "prompt": DEFAULT_AI_PROMPT_TEMPLATE,
            "body": DEFAULT_AI_REQUEST_BODY_TEMPLATE,
            "path": DEFAULT_AI_RESPONSE_TEXT_PATH,
        },
        "popout": {"id": app.popout_id, "url": _popout_url(request, app)},
        "limits": {
            "minutes": POLICY.max_minutes if app.visitor else 0,
            "places": POLICY.max_listeners if app.visitor else 0,
        },
    }


def _hide_servers(text: str) -> str:
    """Take this site's own server addresses out of a visitor's log."""
    main = main_settings()
    for key in KEY_OF_ADDRESS:
        address = main.get(key) or ""
        if not address or address == DEFAULTS.get(key):
            continue
        parts = urlsplit(address)
        for secret in (address, parts.netloc, parts.hostname or ""):
            if secret:
                text = text.replace(secret, "[this site's server]")
    return text


def _change(app: VoiceTranslatorApp, data: dict, owner: bool) -> dict:
    good, bad = clean(data)
    choices = {
        "vosk_model": [""] + [path for _, path in models_for(not app.visitor)],
        "custom_font": [""] + fonts(),
        "moonshine_language": [code for _, code in MOONSHINE_LANGUAGES],
    }
    for key, allowed in choices.items():
        if key in good and good[key] not in allowed:
            del good[key]
            bad[key] = "not available here"
    if app.visitor or not owner:
        for key in OWNER_KEYS:
            if key in good:
                del good[key]
                bad[key] = "only for the owner"
        if good.get("audio_mode") == "hardware":
            del good["audio_mode"]
            bad["audio_mode"] = "only for the owner"
    # A saved key was meant for the old address (see KEY_OF_ADDRESS).
    forgotten = []
    for address, key in KEY_OF_ADDRESS.items():
        if address in good and good[address] != app.settings.get(address):
            if key not in good and app.settings.get(key):
                good[key] = ""
                forgotten.append(key)
    restart = app.is_running and any(
        k in _NEEDS_RESTART and v != app.settings.get(k) for k, v in good.items()
    )
    app.settings.update(good)
    app.apply_settings(good)
    return {
        "settings": _public_settings(app, owner),
        "saved_keys": _saved_keys(app),
        "refused": bad,
        "forgotten": forgotten,
        "restart": restart,
    }


def _check_whisper(app: VoiceTranslatorApp) -> str:
    s = app.effective_settings()
    host = (s["whisper_host"] or "").rstrip("/")
    if not host:
        return "❌ Fill in the server address first."
    http = app.http_for("whisper") or requests.Session()
    if s.get("whisper_api_key"):
        http.headers["Authorization"] = f"Bearer {s['whisper_api_key']}"
    answered = False
    try:
        for path in ("", "/health", "/models"):
            r = http.get(host + path, timeout=5, stream=True)
            r.close()
            if r.status_code == 200:
                return "✅ The Whisper server answers."
            if r.status_code in (401, 403):
                return "❌ The server refuses the key."
            answered = True
    except requests.exceptions.RequestException:
        pass
    if answered:
        return "⚠️ The server answers, but it doesn't look like Whisper."
    return "❌ Can't reach that server."


def _check_discord(app: VoiceTranslatorApp) -> str:
    problem = bridge_available()
    if problem:
        return f"❌ {problem}"
    token = (app.settings.get("discord_bot_token") or "").strip()
    if not token and not app.visitor:
        token = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
    if not token:
        return "❌ Fill in the bot token first."
    res = check_bot(token, (app.settings.get("discord_user_id") or "").strip())
    if res.get("type") != "check":
        return f"❌ {res.get('message', 'The check failed.')}"
    guilds = res.get("guilds") or []
    lines = [f"✅ {res.get('bot')} works, on {len(guilds)} server(s)"]
    if guilds:
        lines.append(
            "Servers: " + ", ".join(guilds[:10]) + (" …" if len(guilds) > 10 else "")
        )
    else:
        lines.append("It isn't on any server yet. Invite it:")
    lines.append(invite_url(res.get("bot_id", "")))
    if res.get("follow_channel"):
        lines.append(f"You're in {res['follow_channel']}: ready to start.")
    elif app.settings.get("discord_user_id"):
        lines.append("You're not in a voice channel it can see.")
    return "\n".join(lines)


def _source_ended(detail) -> str:
    detail = re.sub(r"[^\w .,:'()-]", "", str(detail or ""))[:80]
    return "🔌 The sound stopped" + (f" ({detail})" if detail else "") + "."


_SAMPLE = ("This is how your captions look", "Así se ven tus subtítulos")


def _captions(app: VoiceTranslatorApp, look: str, sample: bool) -> dict:
    """What is on screen and how it looks. `sample`: an example when nothing is."""
    out = app.captions()
    out["sample"] = sample and not out["recognized"] and not out["translated"]
    if out["sample"]:
        said, translated = _SAMPLE[0], (
            _SAMPLE[1] if app.settings["enable_translation"] else ""
        )
        if app.by_speaker:
            out["speakers"] = [
                {
                    "id": "1",
                    "name": "Ana",
                    "avatar": "",
                    "rec": said,
                    "tra": translated,
                },
                {
                    "id": "2",
                    "name": "Sam",
                    "avatar": "",
                    "rec": "One line for each person",
                    "tra": "",
                },
            ]
        else:
            out.update(recognized=said, translated=translated)
    out["look"] = app.look(look)
    return out


def _state(app: VoiceTranslatorApp, since: int, sample: bool, look: str = "") -> dict:
    worker = app.whisper_worker
    out = {
        **_captions(app, look, sample),
        "running": app.is_running,
        "starting": app.starting,
        "testing": app.is_monitoring,
        "audio_mode": app.source if app.is_running else app.settings["audio_mode"],
        "engine": app.engine if app.is_running else "",
        "problem": next(
            ({"part": p, "text": t} for p, t in dict(app.problems).items()), None
        ),
        "audio_client": app.has_audio_client,
        "stop_reason": app.stop_reason,
        "level": round(app.monitor_level, 5),
        "hearing": app.hearing,
        "writing": bool(worker is not None and not worker.idle),
        "translating": app.translation.busy,
        "rev": app.transcript.rev,
        "since": app._started_at if app.is_running else 0,
        "now": time.time(),
    }
    if since < out["rev"]:
        out["lines"] = app.transcript.since(since)
        out["oldest"] = app.transcript.oldest()  # what came before is gone
    left = app.minutes_left()
    if left is not None:
        out["minutes_left"] = round(max(0.0, left), 1)
    if app.visitor and POLICY.max_listeners:
        out["listeners"] = listeners()
    return out


# The page runs only its own files. Styles in the captions themselves are inline.
_PAGE_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: https://cdn.discordapp.com; font-src 'self'; "
    "connect-src 'self' ws: wss:; manifest-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
# The popout may be shown inside other pages.
_POPOUT_CSP = _PAGE_CSP.replace("; frame-ancestors 'none'", "")
# Changes with the popout's own files: an open popout then loads itself again.
_POPOUT_VERSION = hashlib.md5(
    POPOUT_PAGE.encode()
    + b"".join((STATIC / f).read_bytes() for f in ("captions.js", "popout.js")),
    usedforsecurity=False,
).hexdigest()[:12]


def create_app() -> FastAPI:
    web = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    web.add_middleware(SessionSlugMiddleware)
    web.add_middleware(GZipMiddleware, minimum_size=2000)

    @web.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        popout = path.startswith("/popout/")
        response.headers.setdefault(
            "Content-Security-Policy", _POPOUT_CSP if popout else _PAGE_CSP
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Permissions-Policy"] = (
            "microphone=(self), display-capture=(self), camera=(), geolocation=()"
        )
        if not path.startswith("/fonts/"):
            response.headers.setdefault(
                "Cache-Control",
                "no-cache" if path.startswith("/static/") else "no-store",
            )
        return response

    @web.get("/")
    async def page():
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @web.get("/favicon.ico")
    async def favicon():
        return FileResponse(STATIC / "favicon-32.png", media_type="image/png")

    @web.get("/robots.txt")
    async def robots():
        return Response(
            "User-agent: *\nDisallow: /api/\nDisallow: /popout\n",
            media_type="text/plain",
        )

    # ── The session ──────────────────────────────────────────────────────────
    @web.get("/api/boot")
    def boot(request: Request, session: str = ""):
        slug = sanitize_slug(session)
        owner = _is_owner(request)
        if not slug:
            slug = DEFAULT_SLUG if owner else secrets.token_urlsafe(12)
        if owner or visitor_id(request.cookies):
            return _everything(request, _open(request, slug))
        # First visit: from now on this browser is known by a random id.
        mark = secrets.token_urlsafe(32)
        response = JSONResponse(
            _everything(
                request, _open(request, slug, visitor_id({VISITOR_COOKIE: mark}))
            )
        )
        _give_cookie(request, response, VISITOR_COOKIE, mark)
        return response

    @web.get("/api/session/{slug}/state")
    def state(
        request: Request,
        slug: str,
        since: int = 0,
        sample: bool = False,
        look: str = "",
    ):
        return _state(_open(request, slug), since, sample, look)

    @web.post("/api/session/{slug}/settings")
    async def change(request: Request, slug: str):
        data = await _body(request)
        return await run_in_threadpool(
            _change, _open(request, slug), data, _is_owner(request)
        )

    @web.post("/api/session/{slug}/start")
    async def start(request: Request, slug: str):
        await _body(request)
        app = _open(request, slug)
        if app.visitor and not _starts.ok(client_ip(request)):
            raise HTTPException(429, "Too many starts. Wait a minute.")
        message = await run_in_threadpool(app.start_recognition)
        return {"message": message, "running": app.is_running}

    @web.post("/api/session/{slug}/stop")
    async def stop(request: Request, slug: str):
        data = await _body(request)
        app = _open(request, slug)
        reason = _source_ended(data["ended"]) if data.get("ended") else None
        message = await run_in_threadpool(app.stop_recognition, reason)
        return {"message": message, "running": app.is_running}

    @web.post("/api/session/{slug}/test-mic")
    async def test_mic(request: Request, slug: str):
        """The server's own sound card. The page tests this device's microphone itself."""
        data = await _body(request)
        app = _open(request, slug)
        if app.visitor or not _is_owner(request):
            raise HTTPException(403, "Only for the owner.")
        call = app.start_mic_monitor if data.get("on") else app.stop_mic_monitor
        return {"message": await run_in_threadpool(call), "testing": app.is_monitoring}

    @web.post("/api/session/{slug}/check")
    async def check(request: Request, slug: str):
        data = await _body(request)
        app = _open(request, slug)
        if app.visitor and not _outside_checks.ok(client_ip(request)):
            raise HTTPException(429, "Too many checks. Wait a minute.")
        what = {"whisper": _check_whisper, "discord": _check_discord}.get(
            data.get("what")
        )
        if what is None:
            raise HTTPException(400, "Nothing to check.")
        return {"message": await run_in_threadpool(what, app)}

    @web.post("/api/session/{slug}/reset")
    async def reset(request: Request, slug: str):
        await _body(request)
        app = _open(request, slug)
        fresh = visitor_start() if app.visitor else {}
        app.settings.update({**DEFAULTS, **fresh})
        if not app.visitor:
            app.settings.update(servers_from_start({}))
        if not app.visitor and not microphones():
            app.settings["audio_mode"] = "browser_mic"
        await run_in_threadpool(
            app.apply_settings,
            {"enable_translation": app.settings["enable_translation"]},
        )
        return _everything(request, app)

    @web.post("/api/session/{slug}/popout")
    async def popout_id(request: Request, slug: str):
        """Another address for OBS: a chosen one, or a random one when empty."""
        data = await _body(request)
        app = _open(request, slug)
        wanted = re.sub(r"[^\w-]", "", str(data.get("id") or ""), flags=re.ASCII)[:64]
        if not wanted:
            app.popout_id = secrets.token_urlsafe(16)
        elif wanted != app.popout_id:
            if await run_in_threadpool(popout_id_in_use, wanted, app.slug):
                raise HTTPException(
                    409, "That name is already used by another session."
                )
            app.popout_id = wanted
        return {"id": app.popout_id, "url": _popout_url(request, app)}

    @web.post("/api/session/{slug}/clear")
    async def clear(request: Request, slug: str):
        await _body(request)
        app = _open(request, slug)
        app.transcript.clear()
        return {"rev": app.transcript.rev}

    @web.get("/api/session/{slug}/log")
    def log(request: Request, slug: str):
        app = _open(request, slug)
        text = app.logger.get_recent_logs(50)
        return {"log": text if _is_owner(request) else _hide_servers(text)}

    @web.post("/api/session/{slug}/close")
    async def close(request: Request, slug: str):
        """Stop it and free its memory. Its settings stay saved."""
        await _body(request)
        slug = sanitize_slug(slug)
        if not may_open(slug, _is_owner(request), visitor_id(request.cookies)):
            raise HTTPException(403, "This session is private.")
        await run_in_threadpool(close_session, slug)
        return {"closed": slug}

    # ── The owner ────────────────────────────────────────────────────────────
    @web.get("/api/sessions")
    def sessions(request: Request):
        if not _is_owner(request):
            raise HTTPException(403, "Only for the owner.")
        with SESSION_LOCK:
            apps = list(SESSION_APPS.values())
        return {
            "sessions": [
                {
                    "name": a.slug,
                    "visitor": a.visitor,
                    "running": a.is_running,
                    "idle": round(time.time() - a.last_active),
                }
                for a in apps
            ]
        }

    @web.post("/api/owner")
    async def owner(request: Request):
        data = await _body(request)
        if data.get("leave"):
            response = JSONResponse({"owner": not POLICY.public})
            response.delete_cookie(OWNER_COOKIE, path="/")
            return response
        if not _key_tries.ok(client_ip(request)):
            raise HTTPException(429, "Too many tries. Wait a minute.")
        if not POLICY.key_is_right(str(data.get("key") or "")):
            raise HTTPException(403, "That's not the owner key.")
        response = JSONResponse({"owner": True})
        _give_cookie(request, response, OWNER_COOKIE, POLICY.owner_token())
        return response

    # ── Sound from the browser ───────────────────────────────────────────────
    @web.websocket("/ws/{slug}")
    async def audio(websocket: WebSocket, slug: str):
        origin = websocket.headers.get("origin")
        hosts = {
            websocket.headers.get("host"),
            websocket.headers.get("x-forwarded-host"),
        }
        if origin and urlsplit(origin).netloc not in hosts:
            await websocket.close(4403)
            return
        try:
            app = _open(websocket, slug)
        except HTTPException:
            await websocket.close(4403)
            return
        await websocket.accept()
        conn_id, previous = app.attach_audio_client(
            websocket, asyncio.get_running_loop()
        )
        if previous is not None:
            # Another tab was streaming into this session — tell it to stop
            # (and not reconnect), so the two don't fight over the session.
            try:
                await previous[1].send_text(json.dumps({"type": "replaced"}))
                await previous[1].close()
            except Exception:
                pass
        # Sound can't come faster than it is spoken, give or take a hiccup.
        flow = Rate(
            per_minute=AUDIO_BYTES_PER_SECOND * 60 * 1.2,
            burst=AUDIO_BYTES_PER_SECOND * 5,
        )
        try:
            while True:
                msg = await websocket.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                if data:
                    if len(data) % 2 == 0 and flow.ok("", len(data)):
                        app.feed_browser_audio(data, conn_id)
                    continue
                try:
                    event = json.loads(msg.get("text") or "{}")
                except ValueError:
                    continue
                if (
                    isinstance(event, dict)
                    and event.get("type") == "source_ended"
                    and app.is_running
                ):
                    # Unplugged, permission taken away or "Stop sharing" pressed.
                    await run_in_threadpool(
                        app.stop_recognition, _source_ended(event.get("reason", ""))
                    )
        except WebSocketDisconnect:
            # The page reconnects by itself after a network blip. If the sound
            # is really gone, the audio watchdog stops the session.
            pass
        except Exception as exc:
            print(f"WebSocket error: {exc}")
        finally:
            app.detach_audio_client(conn_id)

    # ── Popout (OBS). Open to whoever has the address ────────────────────────
    def _by_popout(request: Request, popout_id: str):
        app = loaded_popout(popout_id)
        # Not open: look through the saved settings, but not endlessly.
        if app is None and _unknown_popouts.ok(client_ip(request)):
            try:
                app = find_app_by_popout_id(popout_id)
            except TooBusy:
                pass
        return app

    @web.get("/popout/{popout_id}")
    def popout(request: Request, popout_id: str):
        if _by_popout(request, popout_id):
            return HTMLResponse(POPOUT_PAGE)
        return HTMLResponse("<h1>Not found</h1>", 404)

    @web.get("/popout_data/{popout_id}")
    def popout_data(request: Request, popout_id: str, look: str = ""):
        app = _by_popout(request, popout_id)
        if not app:
            return JSONResponse({"error": "Not found"}, 404)
        return {**app.captions(), "look": app.look(look), "style_key": _POPOUT_VERSION}

    @web.get("/fonts/{filename}")
    def font(filename: str):
        if filename not in fonts():
            return JSONResponse({"error": "Font not found"}, 404)
        return FileResponse(Path("fonts") / filename, media_type="font/ttf")

    web.mount("/static", StaticFiles(directory=STATIC), name="static")
    return web
