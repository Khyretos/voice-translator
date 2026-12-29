"""What was said in a session, newest last. In memory only."""

import threading
import time
from collections import deque


class Transcript:
    """
    Every change gets the next number (`rev`), so a page asks for what is new
    since the last number it saw.
    """

    def __init__(self, size: int = 500):
        self._lines: deque = deque(maxlen=size)
        self._lock = threading.Lock()
        self.rev = 0

    def add(self, text: str, who: str = "") -> None:
        with self._lock:
            self.rev += 1
            self._lines.append(
                {
                    "id": self.rev,
                    "rev": self.rev,
                    "at": time.time(),
                    "who": who,
                    "text": text,
                    "translated": "",
                }
            )

    def translate(self, text: str, translated: str) -> None:
        """Fill in the translation of the newest line that says `text`."""
        with self._lock:
            for line in reversed(self._lines):
                if line["text"] == text and not line["translated"]:
                    self.rev += 1
                    line["translated"] = translated
                    line["rev"] = self.rev
                    return

    def since(self, rev: int) -> list[dict]:
        with self._lock:
            return [dict(line) for line in self._lines if line["rev"] > rev]

    def oldest(self) -> int | None:
        """The first line that is still kept."""
        with self._lock:
            return self._lines[0]["id"] if self._lines else None

    def clear(self) -> None:
        with self._lock:
            self._lines.clear()
            self.rev += 1
