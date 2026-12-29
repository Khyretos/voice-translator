"""
The translating half of a session. It has its own thread, so a slow translator
never holds back the recognized text.
"""

import queue
import threading

from problems import NotTranslated
from recognizers import ARGOS_AVAILABLE, ArgosTranslator, WhisperRecognizer
from translators import TranslationService


class Translating:
    def __init__(self, app):
        self.app = app
        self._queue: queue.Queue = queue.Queue()
        self._busy = False
        self._argos = ArgosTranslator(logger=app.logger) if ARGOS_AVAILABLE else None
        # One client per server, until its settings change: a new one for every
        # sentence would mean a new connection every time.
        self._clients: dict[str, tuple] = {}
        threading.Thread(target=self._loop, daemon=True).start()

    @property
    def busy(self) -> bool:
        return self._busy or not self._queue.empty()

    def add(
        self,
        text: str,
        audio: bytes | None,
        speaker: str | None = None,
        waiting: bool = False,
    ) -> None:
        """
        Translate `text` for the captions. `waiting`: the text itself isn't on
        screen yet, because it is shown together with its translation.
        """
        self._queue.put((text, audio, speaker, waiting))

    def close(self) -> None:
        self._queue.put(None)

    def forget_clients(self) -> None:
        """Close the connections."""
        self._clients = {}

    def _loop(self) -> None:
        app = self.app
        while True:
            item = self._queue.get()
            if item is None:
                return
            self._busy = True
            try:
                text, audio, speaker, waiting = item
                if speaker is not None:
                    # Skip what this speaker has already said something after:
                    # with many people talking, a slow translator would fall
                    # further and further behind.
                    if not app.speaker_board.is_current(speaker, text):
                        continue
                elif not waiting and self._newer_waits():
                    continue  # only the newest line is on screen
                translated = self.translate(text, audio)
                app.transcript.translate(text, translated)
                if speaker is not None:
                    app.speaker_board.set_translation(speaker, text, translated)
                elif waiting:
                    app.subtitles.add(text, translated)
                else:
                    app.subtitles.set_translation(text, translated)
            except Exception as exc:
                app.logger.log(f"Translation error: {exc}", level="error")
            finally:
                self._busy = False

    def _newer_waits(self) -> bool:
        with self._queue.mutex:
            return any(
                item is not None and item[2] is None for item in self._queue.queue
            )

    def translate(self, text: str, audio: bytes | None = None) -> str:
        """Translate the chosen way. "" when it fails: the page says why, the captions go on."""
        try:
            translated = self._translate(text, audio)
        except NotTranslated as exc:
            self.app.report("translation", str(exc))
            return ""
        except Exception as exc:
            self.app.logger.log(f"Translation error: {exc}", level="error")
            self.app.report("translation", "The translation failed. The log says why.")
            return ""
        if translated:
            self.app.report("translation", None)
        return translated

    def _translate(self, text: str, audio: bytes | None) -> str:
        app = self.app
        s = app.effective_settings()
        mode = s["translation_mode"]
        if mode == "argos":
            if not self._argos:
                raise NotTranslated("Argos isn't installed on this server.")
            return self._argos.translate(
                text, s["argos_source_lang"], s["argos_target_lang"]
            )
        if mode == "whisper":
            if not audio:
                return ""
            whisper = self._client("whisper_translate", s)

            def call():
                result = whisper.translate(audio)
                if whisper.problem:
                    raise NotTranslated(whisper.problem)
                return result

            return app.on_site_server("whisper_translate", call)
        service = self._client(mode, s)
        return app.on_site_server(
            mode,
            lambda: service.translate(
                text, s["source_language"].split("-")[0], s["target_language"]
            ),
        )

    def _client(self, service: str, s: dict):
        made_for = {k: v for k, v in s.items() if k.startswith(f"{service}_")}
        clients = self._clients
        if service not in clients or clients[service][0] != made_for:
            http = self.app.http_for(service)
            clients[service] = made_for, (
                WhisperRecognizer.from_settings(s, service, self.app.logger, http)
                if service == "whisper_translate"
                else TranslationService(s, self.app.logger, http=http)
            )
        return clients[service][1]
