"""
VoiceTranslatorApp: one session, from sound to captions.

    sound ──> audio_queue ──> a speech engine ──> result_queue ──> captions
                                                       └──> translating.py

What sessions share is in registry.py, making and closing them in sessions.py,
and the web side in web.py.
"""

import asyncio
import json
import os
import queue
import re
import secrets
import threading
import time

import sounddevice as sd
from vosk import KaldiRecognizer

import vosk_models
from access import public_only_session
from audio_input import level_of, microphones, open_input_stream
from captions import look_of
from discord_pipeline import DiscordPipeline
from live_whisper import LiveWhisperWorker
from logger import Logger
from recognizers import (
    _MOONSHINE_AVAILABLE,
    MoonshineRecognizer,
    WhisperRecognizer,
    clean_whisper_text,
    why_not,
)
from registry import (
    POLICY,
    SITE_SLOTS,
    claim_place,
    main_settings,
    models_for,
    servers_from_start,
    visitor_start,
)
from settings_schema import DEFAULTS, SERVICES, clean
from settings_store import load_saved_settings, persist_settings
from subtitles import SpeakerBoard, SubtitleManager
from transcript import Transcript
from translating import Translating
from vad import FastVAD

# A caption later than this is no use any more.
_SITE_WAIT_S = 15
# Words in progress (Whisper): at most one request per interval, and only when
# there is enough sound for a guess that means something.
_INTERIM_INTERVAL_S = 0.8
_INTERIM_MIN_AUDIO_MS = 800
# When recognizing falls this far behind (blocks are 30 to 40 ms), skip old
# sound instead of writing down what was said ever longer ago.
_BACKLOG_MAX_BLOCKS = 100
_BACKLOG_KEEP_BLOCKS = 10
_UTTERANCE_MAX_BYTES = 30 * 32000  # 30 seconds
# See check_audio_watchdog.
_SOUND_CARD_QUIET_S = 3.0
_BROWSER_START_S = 30.0


class CannotStart(Exception):
    """Why listening can't start, in words for the page."""


class VoiceTranslatorApp:
    def __init__(self, slug: str, visitor: bool = False, ip: str = "", visitor_id: str = ""):
        # A session made by a visitor of an open site: private servers are out
        # of reach, the limits in access.Policy apply, nothing said is written
        # to disk.
        self.visitor = visitor
        self.ip = ip
        self.slug = slug
        self.last_active = time.time()
        self.logger = Logger(session_id=slug, keep=not visitor)
        self.settings = self._first_settings(visitor_id)

        self.is_running = False
        self.is_monitoring = False  # testing the server's microphone
        self.starting = False
        # What this run was started with. Changing these settings while it
        # listens takes effect at the next Start.
        self.engine = ""
        self.source = ""
        self.stop_reason: str | None = None
        self._started_at = 0.0
        # What isn't working right now: {"speech" or "translation": why}.
        self.problems: dict[str, str] = {}

        self.audio_queue: queue.Queue = queue.Queue()
        self.result_queue: queue.Queue = queue.Queue()
        self.monitor_level = 0.0  # how loud it is now
        self._last_audio_at = 0.0
        self._last_interim_at = 0.0
        self._last_backlog_warning = 0.0
        self._utterance = bytearray()  # sound of the sentence Vosk is working on

        self.process_thread: threading.Thread | None = None
        self.stream = None
        self._monitor_stream = None
        self.vad: FastVAD | None = None
        self.model = None
        self._model_path: str | None = None
        self.recognizer = None
        self.moonshine: MoonshineRecognizer | None = None
        self.whisper_worker: LiveWhisperWorker | None = None
        self.discord: DiscordPipeline | None = None

        # The one browser tab that sends sound: (id, WebSocket, event loop).
        self._audio_client: tuple | None = None
        self._audio_client_lock = threading.Lock()
        # Starting and stopping, one at a time: Vosk crashes the whole process
        # when one thread deletes a recognizer that another is using.
        self._control_lock = threading.RLock()

        self.transcript = Transcript()
        self.subtitles = SubtitleManager()
        self.speaker_board = SpeakerBoard()  # a line for each person in a call
        self.apply_subtitle_settings()
        self.translation = Translating(self)
        self._captions_thread = threading.Thread(target=self._captions_loop, daemon=True)
        self._captions_thread.start()

    def _first_settings(self, visitor_id: str) -> dict:
        """As they were saved (checked again: files can be edited), or a good start."""
        saved = load_saved_settings(self.slug, seed=not self.visitor)
        if not saved:
            if self.visitor:
                saved = visitor_start()
            elif not microphones():
                saved = {"audio_mode": "browser_mic"}  # no sound card here, e.g. in Docker
        if saved.get("audio_mode") == "browser":  # its name in older versions
            saved["audio_mode"] = "browser_mic"
        settings = {**DEFAULTS, **clean(saved)[0]}
        if self.visitor:
            settings["visitor"] = True
            settings["visitor_id"] = str(saved.get("visitor_id") or visitor_id)
        else:
            settings.update(servers_from_start(saved))
        # Saved with the rest, so a browser source in OBS keeps its address.
        settings["popout_id"] = re.sub(r"[^\w-]", "", str(saved.get("popout_id") or ""))[:64]
        if not settings["popout_id"]:
            settings["popout_id"] = secrets.token_urlsafe(16)
            persist_settings(self.slug, settings)
        return settings

    # ── Settings ──────────────────────────────────────────────────────────────
    @property
    def popout_id(self) -> str:
        return self.settings["popout_id"]

    @popout_id.setter
    def popout_id(self, value: str):
        self.settings["popout_id"] = value
        persist_settings(self.slug, self.settings)

    def apply_settings(self, changed: dict) -> None:
        """Push new values into whatever is running, and save them."""
        if self.vad:
            self._tune(self.vad)
        discord = self.discord
        if discord is not None:
            for speaker in list(discord.speakers.values()):
                if speaker.vad is not None:
                    self._tune(speaker.vad)
            if "discord_ignore_ids" in changed:
                discord.set_ignore(changed["discord_ignore_ids"])
        self.apply_subtitle_settings()
        if changed.get("enable_translation") is False:
            self.subtitles.clear_translation()
        persist_settings(self.slug, self.settings)

    def apply_subtitle_settings(self) -> None:
        s = self.settings
        self.speaker_board.update_settings(
            fade_timeout=s["fade_timeout"], max_speakers=s["discord_max_speakers"])
        self.subtitles.update_settings(
            mode=s["subtitle_mode"], cps=s["subtitle_cps"],
            max_lines=s["subtitle_max_lines"], fade_timeout=s["fade_timeout"])

    # ── Servers ───────────────────────────────────────────────────────────────
    def effective_settings(self) -> dict:
        """
        This session's settings, with "This site's" servers filled in from the
        owner's main session. Only for making requests: never send it to a page.
        """
        s = dict(self.settings)
        main = None
        for service, keys in SERVICES.items():
            if s.get(f"{service}_server") == "site":
                if main is None:
                    main = main_settings()
                s.update({k: main[k] for k in keys})
        return s

    def _uses_site(self, service: str) -> bool:
        return self.settings.get(f"{service}_server") == "site"

    def http_for(self, service: str):
        """A visitor's own server has to be on the public internet."""
        if self.visitor and not self._uses_site(service):
            return public_only_session()
        return None

    def on_site_server(self, service: str, call, wait: float = _SITE_WAIT_S):
        """Run `call`, waiting for a free place if it's a visitor on this site's server."""
        if not (self.visitor and self._uses_site(service)):
            return call()
        slots = SITE_SLOTS[service]
        if not slots.acquire(timeout=wait):
            if wait:
                self.logger.log("This site's server is busy — skipped a piece", level="warning")
            return ""
        try:
            return call()
        finally:
            slots.release()

    def report(self, part: str, why: str | None) -> None:
        """Tell the page that speech or translation fails, or that it works again."""
        if why:
            self.problems[part] = why
        else:
            self.problems.pop(part, None)

    # ── The server's own microphone ───────────────────────────────────────────
    def _on_sound(self, indata, frames, time_info, status):
        """Called by the sound card, about 33 times a second."""
        self.monitor_level = level_of(indata)
        if self.is_running:
            self._last_audio_at = time.time()
            self.audio_queue.put(bytes(indata))

    def start_mic_monitor(self) -> str:
        """Only the level, to test a microphone."""
        if not self._control_lock.acquire(timeout=2.0):
            return "⏳ Still starting or stopping. Try again in a moment."
        try:
            if self.is_running:
                return "⚠️ It's already listening: watch the bar."
            if self.is_monitoring:
                return "✅ Testing the microphone"
            if self.settings["microphone"] is None:
                return "❌ Pick a microphone first."
            self._monitor_stream = open_input_stream(
                self.settings["microphone"], self._on_sound, logger=self.logger)
            self._monitor_stream.start()
            self.is_monitoring = True
            return "✅ Testing the microphone"
        except Exception as exc:
            self._monitor_stream = None
            return f"❌ The microphone doesn't work: {exc}"
        finally:
            self._control_lock.release()

    def stop_mic_monitor(self) -> str:
        if not self._control_lock.acquire(timeout=5.0):
            return "⏳ Still busy. Try again in a moment."
        try:
            _close_stream(self._monitor_stream)
            self._monitor_stream = None
            self.is_monitoring = False
            self.monitor_level = 0.0
            return "⏹️ Stopped"
        finally:
            self._control_lock.release()

    # ── Sound from a browser ──────────────────────────────────────────────────
    def attach_audio_client(self, websocket, loop) -> tuple[int, tuple | None]:
        """
        Make this the tab that sends sound. Returns its id and the tab it takes
        over from: two at once would mix their sound, so the newest one wins.
        """
        conn_id = id(websocket)
        with self._audio_client_lock:
            previous = self._audio_client
            self._audio_client = (conn_id, websocket, loop)
        return conn_id, previous

    def detach_audio_client(self, conn_id: int):
        with self._audio_client_lock:
            if self._audio_client and self._audio_client[0] == conn_id:
                self._audio_client = None

    @property
    def has_audio_client(self) -> bool:
        return self._audio_client is not None

    def feed_browser_audio(self, data: bytes, conn_id: int):
        # Dropped while stopped, or the next Start would begin with old sound.
        client = self._audio_client
        if not self.is_running or client is None or client[0] != conn_id:
            return
        if not self.source.startswith("browser"):
            return
        self._last_audio_at = time.time()
        self.audio_queue.put(data)
        self.touch()

    def _tell_audio_client(self, message: dict):
        client = self._audio_client
        if not client:
            return
        _, ws, loop = client
        try:
            asyncio.run_coroutine_threadsafe(ws.send_text(json.dumps(message)), loop)
        except Exception:
            pass

    # ── Recognizing ───────────────────────────────────────────────────────────
    def _max_segment_ms(self) -> int:
        return int(self.settings["whisper_max_segment_s"] * 1000) if self.engine == "whisper" else 0

    def make_vad(self) -> FastVAD:
        vad = FastVAD()
        self._tune(vad)
        return vad

    def _tune(self, vad: FastVAD):
        s = self.settings
        vad.update_threshold(s["vad_threshold"])
        vad.update_end_silence_ms(s["vad_end_silence_ms"])
        vad.update_max_segment_ms(self._max_segment_ms())
        vad.update_min_speech_ms(s["vad_min_speech_ms"])
        vad.update_noise_filter_threshold(s["noise_filter_threshold"])

    @property
    def hearing(self) -> bool:
        """Someone is speaking right now, as far as the speech detector can tell."""
        vad = self.vad
        return bool(self.is_running and vad is not None and vad.in_speech)

    def _process_loop(self):
        """Takes sound off the queue and gives it to the speech engine."""
        while self.is_running:
            try:
                discord = self.discord
                if discord is not None:
                    discord.tick()
                self._skip_backlog()
                data = self.audio_queue.get(timeout=0.03)  # about one block
                if isinstance(data, tuple):  # ("discord", user id, sound)
                    if discord is not None:
                        discord.process(data[1], data[2])
                elif self.engine == "vosk":
                    self._feed_vosk(data)
                elif self.engine == "moonshine":
                    self._feed_moonshine(data)
                else:
                    self._feed_whisper(data)
            except queue.Empty:
                continue
            except Exception as exc:
                self.logger.log(f"Audio processing error: {exc}", level="error")

    def _start_processing(self):
        self.process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.process_thread.start()

    def _skip_backlog(self):
        # Discord: one 20 ms block per speaker, so allow more.
        scale = self.discord.active_speakers if self.discord is not None else 1
        if self.audio_queue.qsize() <= _BACKLOG_MAX_BLOCKS * scale:
            return
        skipped = _empty(self.audio_queue, keep=_BACKLOG_KEEP_BLOCKS * scale)
        now = time.monotonic()
        if now - self._last_backlog_warning > 10:
            self._last_backlog_warning = now
            self.logger.log(
                f"Recognizing fell behind — skipped {skipped} blocks of old sound to stay live",
                level="warning")

    def _feed_vosk(self, data: bytes):
        recognizer, vad = self.recognizer, self.vad
        if recognizer is None or vad is None:
            return  # just stopped
        # Vosk decides by itself where a sentence ends.
        sound = vad.preprocess_block(data)
        self._utterance.extend(sound)
        del self._utterance[:-_UTTERANCE_MAX_BYTES]
        if self.vosk_feed(recognizer, sound, None, self._utterance):
            self._utterance.clear()

    def vosk_feed(self, recognizer, pcm: bytes, speaker: str | None, said: bytearray | None = None) -> bool:
        """Give Vosk sound. True when a sentence ended. `said`: the sound of the whole sentence."""
        if recognizer.AcceptWaveform(pcm):
            text = json.loads(recognizer.Result()).get("text", "").strip()
            if text:
                self.logger.log(f"Recognized: {text}", level="info")
                self.result_queue.put(("final", text, bytes(said or pcm), speaker))
            return True
        if self.settings["display_interim"]:
            partial = json.loads(recognizer.PartialResult()).get("partial", "").strip()
            if partial:
                self.result_queue.put(("interim", partial, None, speaker))
        return False

    def _feed_moonshine(self, data: bytes):
        # Moonshine finds the sentences by itself too.
        moonshine, vad = self.moonshine, self.vad
        if moonshine is not None and vad is not None:
            moonshine.add_audio(vad.preprocess_block(data))

    def _moonshine_result(self, text: str, is_final: bool):
        if not text or not self.is_running:
            return
        if is_final:
            why = why_not(text)
            if why:
                self.logger.log(f"Left out ({why}): {text}", level="debug")
            else:
                self.result_queue.put(("final", text, None, None))
        elif self.settings["display_interim"]:
            self.result_queue.put(("interim", text, None, None))

    def _feed_whisper(self, data: bytes):
        worker, vad = self.whisper_worker, self.vad
        if worker is None or vad is None:
            return
        rejected = vad.rejected
        for sentence in vad.process_chunk(data):
            worker.submit_final(sentence)
            self._last_interim_at = time.monotonic()
        if vad.rejected != rejected:
            self.logger.log("Ignored a short sound that isn't speech", level="debug")
        if self.settings["whisper_interim"]:
            self._last_interim_at = self.maybe_submit_interim(vad, worker, self._last_interim_at)

    @staticmethod
    def maybe_submit_interim(vad: FastVAD, worker: LiveWhisperWorker, last_at: float) -> float:
        """
        Ask for the words of the sentence in progress, but only when the worker
        has nothing else to do, so it never delays a finished sentence. Returns
        when this was last done.
        """
        if (
            vad.in_speech
            and vad.current_segment_ms() >= _INTERIM_MIN_AUDIO_MS
            and time.monotonic() - last_at >= _INTERIM_INTERVAL_S
            and worker.idle
            and worker.submit_interim(vad.current_segment())
        ):
            return time.monotonic()
        return last_at

    def make_whisper_worker(self, speaker: str | None = None) -> LiveWhisperWorker:
        """A Whisper client with its own connection: one for each person who speaks."""
        client = WhisperRecognizer.from_settings(
            self.effective_settings(), "whisper", self.logger, self.http_for("whisper"),
            fast=self.settings["whisper_low_latency"])
        return LiveWhisperWorker(
            transcribe_fn=lambda audio, interim: self.whisper_transcribe(client, audio, interim),
            on_final=lambda text, audio: self._whisper_result("final", text, audio, speaker),
            on_interim=lambda text: self._whisper_result("interim", text, None, speaker),
            logger=self.logger,
        )

    def whisper_transcribe(self, client: WhisperRecognizer, audio: bytes, interim: bool) -> str:
        def call():
            # Late words in progress are useless: give up quickly on those.
            text = client.transcribe(
                audio, language=self.settings["whisper_language"], timeout=10 if interim else 30)
            self.report("speech", client.problem)
            return text

        # Words in progress never wait for a place, finished sentences do.
        return self.on_site_server("whisper", call, wait=0 if interim else _SITE_WAIT_S)

    def _whisper_result(self, kind: str, text: str, audio: bytes | None, speaker: str | None):
        text = clean_whisper_text(text, self.logger)
        # The last sentence may still come in after Stop.
        if text and (kind == "final" or self.is_running):
            self.result_queue.put((kind, text, audio, speaker))

    # ── Start ─────────────────────────────────────────────────────────────────
    def start_recognition(self) -> str:
        # Don't wait: a second click shouldn't become a second start.
        if not self._control_lock.acquire(timeout=0.1):
            return "⏳ Already starting or stopping. Wait a moment."
        try:
            refused = claim_place(self)
            if refused:
                return refused
            if self.is_running:
                # After a reload the page sends its sound again and presses Start.
                return "✅ Listening" if self.source.startswith("browser") else "⚠️ It's already listening."
            self.engine = self.settings["recognition_engine"]
            self.source = self.settings["audio_mode"]
            self._load_engine()
            if self.is_monitoring:
                self.stop_mic_monitor()
            self.vad = self.make_vad()
            self.subtitles.clear()
            self.speaker_board.clear()
            self._utterance.clear()
            _empty(self.audio_queue)
            self.problems.clear()
            self.stop_reason = None
            self._started_at = time.time()
            # A sound card should call right away. 0: nothing heard yet.
            self._last_audio_at = self._started_at if self.source == "hardware" else 0.0
            self.is_running = True
            self._open_source()
            self.logger.log("✅ Listening", level="success")
            return "✅ Listening"
        except Exception as exc:
            message = str(exc) if isinstance(exc, CannotStart) else f"❌ It can't start: {exc}"
            self.logger.log(message, level="error")
            if self.is_running:
                self.stop_recognition(reason=message)
            else:
                self._unload_engine()
            return message
        finally:
            self.starting = False
            self._control_lock.release()

    def _load_engine(self):
        if self.visitor and self.source == "hardware":
            raise CannotStart("❌ Pick your own microphone under “Listen to”.")
        if self.source == "discord" and self.engine == "moonshine":
            raise CannotStart("❌ A Discord call works with Whisper or Vosk, not with Moonshine.")
        self._unload_engine()
        if self.engine == "vosk":
            usable = [path for _, path in models_for(owner=not self.visitor)]
            path = self.settings["vosk_model"] or (usable[0] if usable else "")
            if path not in usable:
                raise CannotStart("❌ No Vosk model for this. Pick another one in Settings → Speech.")
            self.model = vosk_models.acquire(path)
            self._model_path = path
            self.recognizer = KaldiRecognizer(self.model, 16000)
        elif self.engine == "whisper":
            self._last_interim_at = 0.0
            self.whisper_worker = self.make_whisper_worker()
        elif self.engine == "moonshine":
            if not _MOONSHINE_AVAILABLE:
                raise CannotStart("❌ Moonshine isn't installed on this server.")
            self.moonshine = MoonshineRecognizer(
                language=self.settings["moonshine_language"],
                cache_dir=self.settings["moonshine_cache_dir"],
                on_result=self._moonshine_result, logger=self.logger)
            self.moonshine.start()

    def _open_source(self):
        if self.source == "discord":
            self.discord = DiscordPipeline(self)
            self._start_processing()
            # Waits until the bot has joined.
            ok, message = self.discord.start(fake_wav=os.environ.get("VT_DISCORD_FAKE_WAV") or None)
            if not ok:
                raise CannotStart(message)
            return
        microphone = self.settings["microphone"]
        if self.source == "hardware" and microphone is not None:
            name = sd.query_devices(microphone, "input")["name"]
            self.logger.log(f"Microphone: {name}", level="info")
            self.stream = open_input_stream(microphone, self._on_sound, logger=self.logger)
            self.stream.start()
        self._start_processing()

    # ── Stop ──────────────────────────────────────────────────────────────────
    def stop_recognition(self, reason: str | None = None) -> str:
        """
        Stop listening and free the memory. `reason` is shown on every open page
        of this session; None when somebody pressed Stop.
        """
        # Wait for a Start that is loading a big model, then undo it cleanly.
        if not self._control_lock.acquire(timeout=30.0):
            return "⏳ Still starting. Press Stop again in a moment."
        try:
            if not self.is_running:
                return "Already stopped"
            self.is_running = False
            self.stop_reason = reason
            message = reason or "⏹️ Stopped"
            self._tell_audio_client({"type": "stopped", "reason": message})
            _close_stream(self.stream)
            self.stream = None
            # Let go of the engine only when nothing uses it any more.
            thread = self.process_thread
            if thread and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=1.0)
            if self.discord is not None:
                discord, self.discord = self.discord, None
                discord.stop()
            _empty(self.audio_queue)
            if self.vad:
                rest = self.vad.flush()
                if rest and self.whisper_worker:
                    self.whisper_worker.submit_final(rest)
                self.vad = None
            self._unload_engine()
            self.monitor_level = 0.0
            self.logger.log(message, level="warning" if reason else "success")
            return message
        finally:
            self._control_lock.release()

    def _unload_engine(self):
        if self.whisper_worker:
            # It finishes the last sentence first. Stop doesn't wait for that.
            threading.Thread(target=self.whisper_worker.close, daemon=True).start()
            self.whisper_worker = None
        if self.moonshine:
            self.moonshine.close()
            self.moonshine = None
        # Gone as soon as nothing points to them, and that's here.
        self.recognizer = None
        self.model = None
        if self._model_path:
            vosk_models.release(self._model_path)
            self._model_path = None

    # ── Watching the sound ────────────────────────────────────────────────────
    def minutes_left(self) -> float | None:
        """How long a visitor's session may still listen. None: no limit."""
        if not self.visitor or not POLICY.max_minutes or not self.is_running:
            return None
        return POLICY.max_minutes - (time.time() - self._started_at) / 60

    def check_audio_watchdog(self):
        """Stop when the sound is really gone. Called about once a second."""
        if not self.is_running:
            return
        if self.process_thread is not None and not self.process_thread.is_alive() and self.is_running:
            # Shouldn't happen: the loop catches everything.
            self.logger.log("Recognizing stopped by itself — restarting it", level="error")
            self._start_processing()
        if self.discord is not None:
            # Discord sends nothing while nobody talks, so it has its own check.
            self.discord.check_health()
        left = self.minutes_left()
        if left is not None and left <= 0:
            self.stop_recognition(
                reason=f"⏱️ Stopped after {POLICY.max_minutes} minutes, so others get a turn. "
                "Press Start to go on.")
            return
        reason = self._why_silent()
        if reason:
            self.stop_recognition(reason=reason)

    def _why_silent(self) -> str | None:
        limit = self.settings["audio_watchdog_seconds"]
        if limit <= 0 or self.source == "discord":
            return None
        now = time.time()
        if self.source == "hardware":
            # A sound card calls every 30 ms, also in silence.
            stream = self.stream
            if stream is not None and not stream.active:
                return "🔌 The microphone stopped. Is it unplugged?"
            if now - self._last_audio_at > min(limit, _SOUND_CARD_QUIET_S):
                return "🔌 Nothing comes in from the microphone. Is it unplugged?"
            return None
        # A page sends all the time too, and reconnects by itself. At the start
        # somebody has to allow the microphone or pick a screen first.
        quiet = now - (self._last_audio_at or self._started_at)
        if quiet > (limit if self._last_audio_at else max(limit, _BROWSER_START_S)):
            return (f"🔌 No sound for {int(quiet)} seconds. The microphone is unplugged, "
                    "sharing stopped or the page was closed.")
        return None

    # ── Captions ──────────────────────────────────────────────────────────────
    def _captions_loop(self):
        while True:
            item = self.result_queue.get()
            if item is None:
                return
            try:
                self._caption(*item)
            except Exception as exc:
                self.logger.log(f"Captions error: {exc}", level="error")

    def _caption(self, kind: str, text: str, audio: bytes | None, speaker: str | None):
        if kind == "interim":
            if speaker is not None:
                self.speaker_board.set_interim(speaker, text)
            else:
                self.subtitles.set_interim(text)
            return
        self.transcript.add(text, self.speaker_board.name_of(speaker) if speaker is not None else "")
        translate = self.settings["enable_translation"]
        # The text shows at once and its translation is filled in later. Except
        # at reading speed: there the two stay together.
        together = translate and speaker is None and self.subtitles.mode != "instant"
        if speaker is not None:
            self.speaker_board.add(speaker, text, "")
        elif not together:
            self.subtitles.add(text, "")
        if translate:
            self.translation.add(text, audio, speaker, waiting=together)

    @property
    def by_speaker(self) -> bool:
        return (self.source if self.is_running else self.settings["audio_mode"]) == "discord"

    def captions(self) -> dict:
        """What is on screen now."""
        translate = self.settings["enable_translation"]
        if not self.by_speaker:
            recognized, translated = self.subtitles.get_display()
            return {"recognized": recognized, "translated": translated if translate else "", "speakers": None}
        rows = self.speaker_board.get_display()
        if not translate:
            rows = [{**r, "tra": ""} for r in rows]
        return {
            "recognized": "\n".join(f"{r['name']}: {r['rec']}" for r in rows),
            "translated": "\n".join(f"{r['name']}: {r['tra']}" for r in rows if r["tra"]),
            "speakers": rows,
        }

    def look(self, known: str = "") -> dict:
        """How the captions look. The CSS only when the page doesn't have this one yet."""
        look = look_of(self.settings)
        out = {"key": look.key, "area": look.area}
        if look.key != known:
            out["css"] = look.css
        return out

    # ── The end ───────────────────────────────────────────────────────────────
    def close(self):
        if self.is_running:
            self.stop_recognition()
        if self.is_monitoring:
            self.stop_mic_monitor()
        self.translation.close()
        self.result_queue.put(None)
        self._captions_thread.join(timeout=2.0)

    def touch(self):
        """Somebody uses this session (see sessions.py)."""
        self.last_active = time.time()


def _empty(q: queue.Queue, keep: int = 0) -> int:
    """Take everything off a queue except the newest `keep`. Returns how many went."""
    gone = 0
    while q.qsize() > keep:
        try:
            q.get_nowait()
        except queue.Empty:
            break
        gone += 1
    return gone


def _close_stream(stream):
    if stream is None:
        return
    # Not stop(): that waits for the last sound, and hangs on an unplugged device.
    for step in (stream.abort, stream.close):
        try:
            step()
        except Exception:
            pass
