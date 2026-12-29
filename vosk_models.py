"""The Vosk models: which are installed, and one shared copy of each in memory."""

import functools
import threading
from pathlib import Path

from vosk import Model

MODELS_DIR = Path("vosk_models")
# Every real model has at least one of these. A half download or some other
# folder would crash Vosk as soon as somebody picks it.
_PARTS = ("am", "conf", "graph", "ivector", "rescore")


def installed() -> list[tuple[str, str]]:
    """(name, path) of every model in vosk_models/."""
    MODELS_DIR.mkdir(exist_ok=True)
    return [
        (item.name, str(item))
        for item in sorted(MODELS_DIR.iterdir())
        if item.is_dir()
        and not item.name.startswith(".")
        and item.name != "temp"
        and any((item / part).exists() for part in _PARTS)
    ]


@functools.lru_cache(maxsize=256)
def _measure(path: str, changed: float) -> float:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6


def folder_mb(path: str) -> float:
    """The size of a model. Counted once, and again when the folder changes."""
    return _measure(path, Path(path).stat().st_mtime)


# A model takes from 50 MB to several GB of memory, and any number of
# recognizers may use the same one. So it is loaded for the first session that
# needs it and let go after the last. Moonshine can't be shared like this: its
# models hold the state of one stream.
_lock = threading.Lock()
_loaded: dict[str, list] = {}  # path -> [model, sessions using it]


def acquire(path: str) -> Model:
    with _lock:
        entry = _loaded.get(path)
        if entry is None:
            print(f"[VOSK] Loading {path}")
            entry = _loaded[path] = [Model(path), 0]
        entry[1] += 1
        return entry[0]


def release(path: str | None) -> None:
    with _lock:
        entry = _loaded.get(path)
        if entry is None:
            return
        entry[1] -= 1
        if entry[1] <= 0:
            print(f"[VOSK] Unloading {path}")
            del _loaded[path]
