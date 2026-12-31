"""
Per-slug settings persistence. One JSON file per slug (see session.py) under
SETTINGS_DIR, so each named session keeps its own settings independently.
"""

import json
import os
import threading
import time
from pathlib import Path

from session import DEFAULT_SLUG, sanitize_slug
from settings_schema import DEFAULTS

SETTINGS_DIR = Path("settings")
SETTINGS_FILE = Path("settings.json")  # legacy single-file location (pre-slugs)

# Keys that are kept between restarts: every setting, the popout/OBS URL id
# (so an OBS browser source keeps working), whether a visitor made it, and which.
PERSISTABLE_KEYS = [*DEFAULTS, "popout_id", "visitor", "visitor_id"]

# Keys that identify one specific session and must never be copied into a
# *different* session when it's seeded from main's settings. Two sessions
# sharing a popout_id would fight over the same OBS URL.
SESSION_UNIQUE_KEYS = ("popout_id", "visitor", "visitor_id")

_settings_save_timers: dict[str, threading.Timer] = {}
_settings_save_lock = threading.Lock()


def _settings_path(slug: str) -> Path:
    return SETTINGS_DIR / f"{sanitize_slug(slug) or 'default'}.json"


def _migrate_vad_threshold_in_place(data: dict) -> dict:
    """Migrate old 0–1 vad_threshold values to dB if present (in-place-ish)."""
    if "vad_threshold" in data:
        v = data["vad_threshold"]
        if isinstance(v, (int, float)) and v > 0:
            import math

            rms = 0.001 + (float(v) ** 1.5) * 0.499
            data["vad_threshold"] = round(
                max(-60.0, min(0.0, 20.0 * math.log10(max(rms, 1e-9)))), 1
            )
            print(f"[SETTINGS] Migrated vad_threshold {v} → {data['vad_threshold']} dB")
    return data


def load_saved_settings(slug: str, seed: bool = True) -> dict:
    """
    Load persisted settings for this slug. Returns empty dict on failure.
    `seed=False`: only its own file, for a visitor (see registry.visitor_start).

    If this slug has never been saved before, seed it from the "main"
    session's *current* settings — so any new named session starts from
    whatever main is configured with right now, rather than defaults. Once
    a new session saves its own settings (which happens automatically on
    the first change), it gets its own file and is independent from then
    on — main's settings changing afterward doesn't retroactively affect
    it. "main" itself, or a session slug matching DEFAULT_SLUG, never seeds
    from itself.

    Falls further back to the legacy single-file settings.json (very old,
    pre-named-sessions installs) if even main has never been saved yet.
    """
    slug = sanitize_slug(slug) or DEFAULT_SLUG
    path = _settings_path(slug)
    try:
        if path.exists():
            with open(path, "r") as f:
                data = _migrate_vad_threshold_in_place(json.load(f))
                print(f"[SETTINGS] Loaded saved settings for '{slug}' from {path}")
                return data

        if not seed:
            return {}

        if slug != DEFAULT_SLUG:
            main_path = _settings_path(DEFAULT_SLUG)
            if main_path.exists():
                with open(main_path, "r") as f:
                    data = _migrate_vad_threshold_in_place(json.load(f))
                    for key in SESSION_UNIQUE_KEYS:
                        data.pop(key, None)
                    print(
                        f"[SETTINGS] No settings file for '{slug}' yet — seeding "
                        f"from the current '{DEFAULT_SLUG}' session's settings"
                    )
                    return data

        if SETTINGS_FILE.exists():
            with open(SETTINGS_FILE, "r") as f:
                data = _migrate_vad_threshold_in_place(json.load(f))
                for key in SESSION_UNIQUE_KEYS:
                    data.pop(key, None)
                print(
                    f"[SETTINGS] No settings file for '{slug}' yet — seeding from "
                    f"legacy {SETTINGS_FILE}"
                )
                return data
    except Exception as e:
        print(f"[WARNING] Could not load settings for '{slug}': {e}")
    return {}


def persist_settings(slug: str, settings: dict):
    """Debounced save of persistable settings to disk (1 s delay), per slug."""
    with _settings_save_lock:
        existing = _settings_save_timers.get(slug)
        if existing is not None:
            existing.cancel()
        snapshot = {k: settings[k] for k in PERSISTABLE_KEYS if k in settings}
        timer = threading.Timer(1.0, _write_settings, args=[slug, snapshot])
        timer.daemon = True
        timer.start()
        _settings_save_timers[slug] = timer


def _write_settings(slug: str, data: dict):
    """Actually write settings to disk (called from timer thread)."""
    try:
        SETTINGS_DIR.mkdir(exist_ok=True)
        path = _settings_path(slug)
        # Whole or not at all: a restart halfway must not leave half a file.
        unfinished = path.with_suffix(".tmp")
        unfinished.write_text(json.dumps(data, indent=2))
        unfinished.replace(path)
    except Exception as e:
        print(f"[WARNING] Could not save settings for '{slug}': {e}")


def find_slug_by_popout_id(popout_id: str) -> str | None:
    """
    Find which saved session owns `popout_id`, by scanning the per-slug
    settings files. Lets /popout/<id> work straight after a server restart,
    before anyone has opened that session's UI to load it into memory —
    which is exactly the state an OBS browser source reconnects in.
    """
    if not popout_id or not SETTINGS_DIR.exists():
        return None
    for path in SETTINGS_DIR.glob("*.json"):
        try:
            with open(path, "r") as f:
                if json.load(f).get("popout_id") == popout_id:
                    return path.stem
        except Exception:
            continue
    return None


def saved_visitor(slug: str) -> str | None:
    """
    Whose saved session this is: a visitor's id, "" for the owner's (or when
    the file can't be read), None when it was never saved.
    """
    path = _settings_path(slug)
    if not path.exists():
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
        # A visitor's session without an id belongs to nobody any more.
        return (
            str(data.get("visitor_id") or "unknown")
            if data.get("visitor") is True
            else ""
        )
    except (OSError, ValueError, AttributeError):
        return ""


def still_used(slug: str) -> None:
    """Somebody came back, so forget_old_visitors() starts counting again."""
    try:
        os.utime(_settings_path(slug))
    except OSError:
        pass  # nothing saved yet


def forget_old_visitors(days: int, keep: set[str]):
    """Delete the saved settings of visitors who haven't been back for `days`."""
    if not SETTINGS_DIR.exists():
        return
    too_old = time.time() - days * 86400
    for path in SETTINGS_DIR.glob("*.json"):
        try:
            if path.stem in keep or path.stat().st_mtime > too_old:
                continue
            if saved_visitor(path.stem):
                path.unlink()
        except OSError:
            continue
