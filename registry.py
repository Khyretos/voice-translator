"""
The open sessions, and what they share: the site's rules, its servers and its
places. Knows nothing about how a session works (app_core.py) or how one is
made and closed (sessions.py).
"""

import threading

from access import Policy
from session import DEFAULT_SLUG
from settings_schema import (
    DEFAULTS,
    OWNER_KEYS,
    SECRET_KEYS,
    SERVICES,
    clean,
    server_from_env,
)
from settings_store import load_saved_settings
from vosk_models import folder_mb, installed

# By name, not by page: that is how a reload or a second tab finds the same
# session again.
SESSION_APPS: dict = {}
SESSION_LOCK = threading.RLock()

POLICY = Policy()
# Visitor requests to this site's own servers that may run at the same time, so
# one busy evening can't take the graphics card away from everything else.
SITE_SLOTS = {
    name: threading.BoundedSemaphore(POLICY.server_slots) for name in SERVICES
}
_PLACES_LOCK = threading.Lock()


# ── This site's servers ───────────────────────────────────────────────────────
def main_settings() -> dict:
    """
    The owner's main settings: what "This site's" servers are. A server set in
    the environment (settings_schema.server_from_env) comes before one typed
    into the page.
    """
    with SESSION_LOCK:
        app = SESSION_APPS.get(DEFAULT_SLUG)
        s = dict(app.settings) if app else None
    if s is None:
        s = {**DEFAULTS, **clean(load_saved_settings(DEFAULT_SLUG))[0]}
    for service in SERVICES:
        s.update(server_from_env(service))
    return s


def servers_from_start(saved: dict) -> dict:
    """The owner's sessions use the servers from the environment, unless they chose otherwise."""
    return {
        f"{service}_server": "site"
        for service in SERVICES
        if f"{service}_server" not in saved and server_from_env(service)
    }


def site_services() -> set[str]:
    """The servers this site can share with visitors: those set up in the main session."""
    if not POLICY.public:
        return {service for service in SERVICES if server_from_env(service)}
    main = main_settings()
    found = set()
    for service in SERVICES:
        host = main[f"{service}_host"]
        if (
            host
            and host != DEFAULTS[f"{service}_host"]
            or main.get(f"{service}_endpoint_url")
        ):
            found.add(service)
    return found


# ── Visitors ──────────────────────────────────────────────────────────────────
def models_for(owner: bool) -> list[tuple[str, str]]:
    """The Vosk models this person may load. Visitors get the ones that fit in memory."""
    models = installed()
    if owner or not POLICY.max_model_mb:
        return models
    return [m for m in models if folder_mb(m[1]) <= POLICY.max_model_mb]


def visitor_start() -> dict:
    """
    What a new visitor begins with: the owner's choices for engine, languages
    and look, this site's servers, and their own microphone. No address, key
    or prompt is copied.
    """
    s = main_settings()
    private = {k for keys in SERVICES.values() for k in keys}
    start = {
        k: v
        for k, v in s.items()
        if k in DEFAULTS
        and k not in private
        and k not in OWNER_KEYS
        and k not in SECRET_KEYS
        and not k.startswith("discord_")
    }
    offered = site_services()
    for service in SERVICES:
        start[f"{service}_server"] = "site" if service in offered else "own"
    if start["recognition_engine"] == "whisper" and "whisper" not in offered:
        start["recognition_engine"] = "vosk"
    if (
        start["translation_mode"] in SERVICES
        and start["translation_mode"] not in offered
    ):
        start["translation_mode"] = "argos"
    if start["translation_mode"] == "whisper" and "whisper_translate" not in offered:
        start["translation_mode"] = "argos"
    start["audio_mode"] = "browser_mic"
    if start["vosk_model"] not in {path for _, path in models_for(owner=False)}:
        start["vosk_model"] = ""
    return start


def _listening(app) -> bool:
    return app.visitor and (app.is_running or app.starting)


def listeners() -> int:
    """Visitor sessions that are listening now."""
    with SESSION_LOCK:
        return sum(_listening(a) for a in SESSION_APPS.values())


def claim_place(app) -> str | None:
    """Take one of the places for visitors, or say why there is none."""
    with _PLACES_LOCK:
        if app.visitor and not app.is_running:
            with SESSION_LOCK:
                busy = [
                    a for a in SESSION_APPS.values() if a is not app and _listening(a)
                ]
            if POLICY.max_listeners and len(busy) >= POLICY.max_listeners:
                return "❌ All places are taken right now. Try again in a few minutes."
            same = sum(a.ip == app.ip for a in busy)
            if POLICY.max_listeners_per_ip and same >= POLICY.max_listeners_per_ip:
                return "❌ You already have other sessions listening. Stop one first."
        app.starting = True
    return None
