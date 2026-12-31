"""Making, finding and closing sessions, and the two threads that watch over them."""

import os
import secrets
import threading
import time

from app_core import VoiceTranslatorApp
from registry import POLICY, SESSION_APPS, SESSION_LOCK
from session import DEFAULT_SLUG
from settings_store import (
    find_slug_by_popout_id,
    forget_old_visitors,
    saved_visitor,
    still_used,
)

# After this many seconds a stopped session nobody uses is taken out of memory.
# 0: never. Its settings stay saved. Visitors' sessions have their own limit.
IDLE_SESSION_TIMEOUT_SECONDS = int(os.environ.get("IDLE_SESSION_TIMEOUT_SECONDS", "0"))


class TooBusy(Exception):
    """No room for another visitor session."""


def may_open(slug: str, owner: bool, visitor_id: str = "") -> bool:
    """
    Whether this person may open this session. The owner: all of them. A
    visitor: only their own, or a new name nobody has yet.
    """
    if owner:
        return True
    if slug == DEFAULT_SLUG or not visitor_id:
        return False
    with SESSION_LOCK:
        app = SESSION_APPS.get(slug)
        if app:
            whose = app.settings.get("visitor_id") if app.visitor else ""
        else:
            whose = saved_visitor(slug)
    return whose is None or secrets.compare_digest(str(whose or ""), visitor_id)


def get_or_create_app(
    slug: str, visitor: bool | None = None, ip: str = "", visitor_id: str = ""
) -> VoiceTranslatorApp:
    """The session called `slug`. `visitor`: who is making it, if it's new
    (None: as it was saved)."""
    with SESSION_LOCK:
        app = SESSION_APPS.get(slug)
        if app is None:
            if visitor is None:
                visitor = (
                    POLICY.public and slug != DEFAULT_SLUG and bool(saved_visitor(slug))
                )
            elif not visitor:
                # The owner opening a visitor's saved session doesn't make it theirs.
                visitor = POLICY.public and bool(saved_visitor(slug))
            if visitor:
                count = sum(a.visitor for a in SESSION_APPS.values())
                if POLICY.max_sessions and count >= POLICY.max_sessions:
                    raise TooBusy
            app = SESSION_APPS[slug] = VoiceTranslatorApp(
                slug, visitor=visitor, ip=ip, visitor_id=visitor_id
            )
            if visitor:
                still_used(slug)
            if not visitor:
                print(f"[SESSION] {slug} opened, {len(SESSION_APPS)} open now")
        if ip and not app.is_running:
            app.ip = ip
    app.touch()
    return app


def close_session(slug: str):
    with SESSION_LOCK:
        app = SESSION_APPS.pop(slug, None)
    if app:
        app.close()
        if app.visitor:
            still_used(slug)  # it may have been open for weeks
        else:
            print(f"[SESSION] {slug} closed")


# ── Popouts ───────────────────────────────────────────────────────────────────
def loaded_popout(popout_id: str) -> VoiceTranslatorApp | None:
    wanted = popout_id.encode()
    with SESSION_LOCK:
        for app in SESSION_APPS.values():
            if secrets.compare_digest(app.popout_id.encode(), wanted):
                return app
    return None


def find_app_by_popout_id(popout_id: str) -> VoiceTranslatorApp | None:
    """
    The session this popout belongs to. Also a saved one that isn't open, so
    that OBS goes on after a restart before anybody opened the page.
    """
    app = loaded_popout(popout_id)
    if app is None:
        slug = find_slug_by_popout_id(popout_id)
        app = get_or_create_app(slug) if slug else None
    return app if app is not None and app.popout_id == popout_id else None


def popout_id_in_use(popout_id: str, except_slug: str) -> bool:
    app = loaded_popout(popout_id)
    if app is not None and app.slug != except_slug:
        return True
    owner = find_slug_by_popout_id(popout_id)
    return owner is not None and owner != except_slug


# ── Watching ──────────────────────────────────────────────────────────────────
def _close_unused():
    """Close stopped sessions nobody uses. One that listens is never touched."""
    last_sweep = 0.0
    while True:
        time.sleep(60)
        now = time.time()
        with SESSION_LOCK:
            unused = [
                slug
                for slug, app in SESSION_APPS.items()
                if not (app.is_running or app.is_monitoring)
                and 0
                < (
                    POLICY.idle_minutes * 60
                    if app.visitor
                    else IDLE_SESSION_TIMEOUT_SECONDS
                )
                < now - app.last_active
            ]
        for slug in unused:
            close_session(slug)
        if POLICY.public and now - last_sweep > 86400:
            last_sweep = now
            with SESSION_LOCK:
                loaded = set(SESSION_APPS)
            forget_old_visitors(POLICY.keep_days, keep=loaded)


def _watch_sound():
    """Stop sessions whose sound is gone (VoiceTranslatorApp.check_audio_watchdog)."""
    while True:
        time.sleep(1.0)
        with SESSION_LOCK:
            apps = list(SESSION_APPS.values())
        for app in apps:
            try:
                app.check_audio_watchdog()
            except Exception as exc:
                print(f"[WATCHDOG] {app.slug}: {exc}")


threading.Thread(target=_close_unused, daemon=True).start()
threading.Thread(target=_watch_sound, daemon=True).start()
