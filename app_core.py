"""
VoiceTranslatorApp: one session, from sound to captions, and the list of sessions.
The web side is in web.py.
"""

import asyncio
import gc
import hashlib
import html
import json
import os
import queue
import re
import secrets
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd
from vosk import KaldiRecognizer, Model

from access import Policy, public_only_session
from audio_input import open_input_stream
from discord_pipeline import DiscordPipeline
from live_whisper import LiveWhisperWorker
from logger import Logger
from problems import NotTranslated

# ── Recognizer / translation backends (see recognizers.py) ───────────────────
from recognizers import (
    _MOONSHINE_AVAILABLE,
    ARGOS_AVAILABLE,
    ArgosTranslator,
    MoonshineRecognizer,
    WhisperRecognizer,
    dots_or_stars,
    is_whisper_hallucination,
)
from session import DEFAULT_SLUG
from settings_schema import (
    DEFAULTS,
    OWNER_KEYS,
    SECRET_KEYS,
    SERVICES,
    clean,
    server_from_env,
)
from settings_store import (
    find_slug_by_popout_id,
    forget_old_visitors,
    load_saved_settings,
    persist_settings,
    saved_visitor,
)
from subtitles import SpeakerBoard, SubtitleManager
from translators import TranslationService
from vad import FastVAD

# ── Session storage ───────────────────────────────────────────────────────────
# Keyed by *slug* (a persistent identity — see SessionSlugMiddleware below),
# not by page. This is what lets a
# tab reload / reconnect / a second tab re-attach to the same running
# session instead of spawning a brand new one.
SESSION_APPS: dict = {}
SESSION_LOCK = threading.RLock()

POLICY = Policy()
# Visitor requests to this site's own servers that may run at the same time, so
# one busy evening can't take the graphics card away from everything else.
_SITE_SLOTS = {name: threading.BoundedSemaphore(POLICY.server_slots) for name in SERVICES}
_SITE_WAIT_S = 15  # a caption later than this is no use any more

# ── Live-pipeline tuning ──────────────────────────────────────────────────────
# Whisper interim captions: at most one partial request per interval, and
# only once the utterance has enough audio for a meaningful guess.
_INTERIM_INTERVAL_S = 0.8
_INTERIM_MIN_AUDIO_MS = 800
# If audio processing falls this far behind (blocks are 30–40 ms), drop the
# oldest blocks instead of transcribing ever-older audio.
_AUDIO_BACKLOG_MAX_BLOCKS = 100  # ~3–4 s
_AUDIO_BACKLOG_KEEP_BLOCKS = 10
# Audio watchdog (see VoiceTranslatorApp.check_audio_watchdog)
_HW_WATCHDOG_MAX_S = 3.0  # a server device calls back every 30 ms, even in silence
_BROWSER_START_GRACE_S = 30.0  # time for the mic prompt / screen-share picker


# ── Font helpers ──────────────────────────────────────────────────────────────
def get_available_fonts():
    """Scan the fonts/ directory for supported font files."""
    fonts_dir = Path("fonts")
    fonts_dir.mkdir(exist_ok=True)
    fonts = []
    for ext in (".ttf", ".otf", ".woff", ".woff2"):
        for file in fonts_dir.glob(f"*{ext}"):
            fonts.append((f"[Custom] {file.stem}", file.name))
    return fonts


# ── VoiceTranslatorApp ────────────────────────────────────────────────────────
class TooBusy(Exception):
    """No room for another visitor session."""


class VoiceTranslatorApp:
    def __init__(self, slug: str, visitor: bool = False, ip: str = "", visitor_id: str = ""):
        # A session made by a visitor of an open site: private servers are out
        # of reach, the limits in access.Policy apply, nothing said is written
        # to disk.
        self.visitor = visitor
        self.ip = ip
        self.starting = False
        # What this run was started with. Changing these settings while it
        # listens takes effect at the next Start.
        self._engine = ""
        self._mode = ""
        # What was said, newest last. In memory only.
        self.transcript: deque = deque(maxlen=500)
        self._transcript_lock = threading.Lock()
        self.transcript_rev = 0
        self._translating = False
        # What isn't working right now: {"speech" or "translation": why}.
        self.problems: dict[str, str] = {}
        self.session_active = True
        self.display_running = True
        self.slug = slug
        self.last_active = time.time()

        self.audio_queue: queue.Queue = queue.Queue()
        self.result_queue: queue.Queue = queue.Queue()
        # Translation runs on its own thread so a slow translator never holds
        # back the recognized text (see _update_display_loop).
        self._translate_queue: queue.Queue = queue.Queue()
        self.is_running = False
        self.is_monitoring = False  # mic-test mode (level only, no recognition)

        self.recognizer = None
        self.model = None
        self._vosk_model_path: str | None = (
            None  # which path self.model is a shared reference to — needed by _unload_vosk to release the right cache entry
        )
        self.whisper_recognizer: WhisperRecognizer | None = None
        self.moonshine_recognizer: MoonshineRecognizer | None = None
        self.argos_translator: ArgosTranslator | None = None
        self.stream = None
        self._monitor_stream = None
        self.vad: FastVAD | None = None
        self.monitor_level: float = 0.0  # latest RMS from hardware mic
        self.whisper_worker: LiveWhisperWorker | None = None
        self._whisper_translator: WhisperRecognizer | None = None
        self._last_interim_at = 0.0
        self._last_backlog_warning = 0.0

        # Audio-source liveness (see check_audio_watchdog)
        self._started_at = 0.0
        self._last_audio_at = 0.0
        # Why the session last stopped + a counter the page polls, so an
        # automatic stop (source disconnected) is shown in every open tab.
        self.stop_reason: str | None = None
        self.state_seq = 0

        # The one browser tab currently streaming audio into this session:
        # (connection id, WebSocket, event loop). A newer tab replaces it.
        self._audio_client: tuple | None = None
        self._audio_client_lock = threading.Lock()

        # Serializes start/stop/monitor transitions. Requests run
        # on their own threads, so without this two clicks on this session (a
        # fast Start-then-Stop, or a double-click) could run
        # start_recognition()/stop_recognition() on two
        # different threads AT THE SAME TIME. That's a real crash vector: Vosk's
        # recognizer/model are C++ objects, and one thread deleting them (stop)
        # while another thread is mid-call into them (start's processing loop,
        # or vice versa) is undefined behavior — it can hard-crash the whole
        # Python process, not just raise a catchable exception. That matches
        # "the service restarts when I start and stop a model."
        self._control_lock = threading.RLock()

        self.vosk_audio_buffer = bytearray()
        self.last_audio_chunk: bytes | None = None

        self.logger = Logger(session_id=slug, keep=not visitor)

        # Build settings: start from defaults, overlay saved settings
        # (checked again: files can be edited, and older versions checked less).
        saved = load_saved_settings(slug, seed=not visitor)
        if not saved:
            saved = visitor_start() if visitor else {}
            if not visitor and not get_microphones():
                saved["audio_mode"] = "browser_mic"  # no sound card here, e.g. in Docker
        # Migrate old "browser" audio_mode value → "browser_mic".
        if saved.get("audio_mode") == "browser":
            saved["audio_mode"] = "browser_mic"
        self.settings: dict = {**DEFAULTS, **clean(saved)[0]}
        if not visitor:
            self.settings.update(servers_from_start(saved))
        self.settings["popout_id"] = re.sub(r"[^\w-]", "", str(saved.get("popout_id") or ""))[:64]
        if visitor:
            self.settings["visitor"] = True
            self.settings["visitor_id"] = str(saved.get("visitor_id") or visitor_id)
        # The popout id lives in settings so it's saved per session and an
        # OBS browser source keeps working across restarts. Generate (and
        # save) one the first time a session exists.
        if not self.settings.get("popout_id"):
            self.settings["popout_id"] = secrets.token_urlsafe(16)
            persist_settings(slug, self.settings)

        # Subtitle manager — settings applied dynamically
        self.subtitles = SubtitleManager(
            mode=self.settings["subtitle_mode"],
            cps=self.settings["subtitle_cps"],
            max_lines=self.settings["subtitle_max_lines"],
            fade_timeout=self.settings["fade_timeout"],
        )

        # One caption row per speaker (Discord source)
        self.speaker_board = SpeakerBoard(
            fade_timeout=self.settings["fade_timeout"],
            max_speakers=self.settings.get("discord_max_speakers", 4),
        )
        self.discord: DiscordPipeline | None = None

        if ARGOS_AVAILABLE:
            self.argos_translator = ArgosTranslator(logger=self.logger)

        self.display_thread = threading.Thread(
            target=self._update_display_loop, daemon=True
        )
        self.display_thread.start()
        self.translate_thread = threading.Thread(
            target=self._translate_loop, daemon=True
        )
        self.translate_thread.start()

    # ── This site's servers ───────────────────────────────────────────────────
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

    def _http(self, service: str):
        """A visitor's own server has to be on the public internet."""
        if self.visitor and not self._uses_site(service):
            return public_only_session()
        return None

    def _on_site_server(self, service: str, call, wait: float = _SITE_WAIT_S):
        """Run `call`, waiting for a free place if it's a visitor on this site's server."""
        if not (self.visitor and self._uses_site(service)):
            return call()
        slots = _SITE_SLOTS[service]
        if not slots.acquire(timeout=wait):
            if wait:
                self.logger.log("This site's server is busy — skipped a piece", level="warning")
            return ""
        try:
            return call()
        finally:
            slots.release()

    def _report(self, part: str, why: str | None) -> None:
        """Tell the page that speech or translation fails, or that it works again."""
        if why:
            self.problems[part] = why
        else:
            self.problems.pop(part, None)

    def _note(self, text: str, speaker: str | None = None) -> None:
        """Add a finished sentence to the transcript."""
        who = ""
        if speaker is not None:
            who = self.speaker_board.name_of(speaker)
        with self._transcript_lock:
            self.transcript_rev += 1
            self.transcript.append(
                {"id": self.transcript_rev, "rev": self.transcript_rev, "at": time.time(),
                 "who": who, "text": text, "translated": ""}
            )

    def _note_translation(self, text: str, translated: str) -> None:
        with self._transcript_lock:
            for line in reversed(self.transcript):
                if line["text"] == text and not line["translated"]:
                    self.transcript_rev += 1
                    line["translated"] = translated
                    line["rev"] = self.transcript_rev
                    return

    def transcript_since(self, rev: int) -> list[dict]:
        with self._transcript_lock:
            return [dict(line) for line in self.transcript if line["rev"] > rev]

    def clear_transcript(self) -> None:
        with self._transcript_lock:
            self.transcript.clear()
            self.transcript_rev += 1

    @property
    def translating(self) -> bool:
        return self._translating or not self._translate_queue.empty()

    @property
    def hearing(self) -> bool:
        """Someone is speaking right now, as far as the speech detector can tell."""
        vad = self.vad
        return bool(self.is_running and vad is not None and vad.in_speech)

    @property
    def popout_id(self) -> str:
        return self.settings.get("popout_id", "")

    @popout_id.setter
    def popout_id(self, value: str):
        self.settings["popout_id"] = value
        persist_settings(self.slug, self.settings)

    # ── Validation helpers ────────────────────────────────────────────────────
    def is_repetitive_garbage(self, text: str) -> bool:
        words = re.findall(r"\b\w+\b", text.lower())
        if len(words) > 10:
            counts: dict = {}
            for w in words:
                counts[w] = counts.get(w, 0) + 1
            if max(counts.values()) > 5:
                self.logger.log(f"Filtered repetitive words: {text}", level="debug")
                return True
        cleaned = re.sub(r"[\s.,!?]", "", text)
        if len(cleaned) > 10:
            max_run = current_run = 1
            for i in range(1, len(cleaned)):
                if cleaned[i] == cleaned[i - 1]:
                    current_run += 1
                    max_run = max(max_run, current_run)
                else:
                    current_run = 1
            if max_run > 5:
                self.logger.log(f"Filtered character run: {text}", level="debug")
                return True
        return False

    def is_valid_transcription(self, text: str) -> bool:
        if re.search(r"<\|.*?\|>", text):
            self.logger.log(f"Filtered (timestamp token): {text}", level="debug")
            return False
        if len(text) > 500:
            self.logger.log(f"Filtered (too long): {text}", level="debug")
            return False
        return not self.is_repetitive_garbage(text)

    def _moonshine_result(self, text: str, is_final: bool):
        """Called by MoonshineRecognizer's listener thread when speech is detected."""
        if not text or not self.is_running:
            return
        if is_final:
            if self.is_valid_transcription(text):
                self.result_queue.put(("final", text))
        elif self.settings.get("display_interim"):
            self.result_queue.put(("interim", text))

    # ── Dynamic settings helpers ──────────────────────────────────────────────
    def apply_vad_settings(self):
        """Push latest threshold + end_silence + noise filter into the running VAD."""
        discord = self.discord
        if discord is not None:
            for sp in list(discord.speakers.values()):
                if sp.vad is not None:
                    self._apply_vad(sp.vad)
        if self.vad:
            self._apply_vad(self.vad)

    def _apply_vad(self, vad: FastVAD):
        vad.update_threshold(self.settings.get("vad_threshold", -30.0))
        vad.update_end_silence_ms(self.settings.get("vad_end_silence_ms", 300))
        vad.update_max_segment_ms(self._max_segment_ms())
        vad.update_min_speech_ms(self.settings.get("vad_min_speech_ms", 200))
        vad.update_noise_filter_threshold(
            self.settings.get("noise_filter_threshold", 0.0)
        )

    def apply_subtitle_settings(self):
        """Push latest subtitle settings into SubtitleManager."""
        self.speaker_board.update_settings(
            fade_timeout=self.settings.get("fade_timeout", 5.0),
            max_speakers=self.settings.get("discord_max_speakers", 4),
        )
        self.subtitles.update_settings(
            mode=self.settings.get("subtitle_mode", "instant"),
            cps=self.settings.get("subtitle_cps", 21),
            max_lines=self.settings.get("subtitle_max_lines", 2),
            fade_timeout=self.settings.get("fade_timeout", 5.0),
        )

    # ── Mic monitoring (test mic, level display without recognition) ──────────
    def _monitor_callback(self, indata, frames, time_info, status):
        samples = np.frombuffer(indata, dtype=np.int16).astype(np.float32) / 32768.0
        frame_len = 160
        n_frames = len(samples) // frame_len
        if n_frames > 0:
            peak_rms = 0.0
            for i in range(n_frames):
                frame = samples[i * frame_len : (i + 1) * frame_len]
                rms = float(np.sqrt(np.mean(frame**2)))
                if rms > peak_rms:
                    peak_rms = rms
            self.monitor_level = peak_rms
        else:
            self.monitor_level = float(np.sqrt(np.mean(samples**2)))

    def start_mic_monitor(self) -> str:
        if not self._control_lock.acquire(timeout=2.0):
            return "⏳ Still starting/stopping — try again in a moment"
        try:
            if self.is_running:
                return "⚠️ Recognition is active — level already visible in the meter"
            if self.is_monitoring:
                return "Already monitoring"
            mic = self.settings.get("microphone")
            if mic is None:
                return "❌ No microphone selected"
            try:
                # 16 kHz if the device supports it, else its own rate
                # resampled to 16 kHz (see audio_input.py). 30 ms blocks.
                self._monitor_stream = open_input_stream(
                    mic, self._monitor_callback, logger=self.logger
                )
                self._monitor_stream.start()
                self.is_monitoring = True
                return "✅ Testing the microphone"
            except Exception as exc:
                return f"❌ Monitor error: {exc}"
        finally:
            self._control_lock.release()

    def stop_mic_monitor(self) -> str:
        if not self._control_lock.acquire(timeout=5.0):
            return "⏳ Still busy — try Stop again in a moment"
        try:
            if self._monitor_stream:
                try:
                    self._monitor_stream.stop()
                    self._monitor_stream.close()
                except Exception:
                    pass
                self._monitor_stream = None
            self.is_monitoring = False
            self.monitor_level = 0.0
            return "⏹️ Monitor stopped"
        finally:
            self._control_lock.release()

    # ── Audio processing ──────────────────────────────────────────────────────
    def audio_callback(self, indata, frames, time_info, status):
        if self.is_running:
            self._last_audio_at = time.time()
            data = bytes(indata)
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0

            frame_len = 160
            n_frames = len(samples) // frame_len
            if n_frames > 0:
                peak_rms = 0.0
                for i in range(n_frames):
                    frame = samples[i * frame_len : (i + 1) * frame_len]
                    rms = float(np.sqrt(np.mean(frame**2)))
                    if rms > peak_rms:
                        peak_rms = rms
                self.monitor_level = peak_rms
            else:
                self.monitor_level = float(np.sqrt(np.mean(samples**2)))

            self.audio_queue.put(data)  # <-- unbounded queue, never blocks

    # ── Browser audio (WebSocket) ─────────────────────────────────────────────
    def attach_audio_client(self, websocket, loop) -> tuple[int, tuple | None]:
        """
        Make `websocket` this session's browser audio source. Returns
        (connection id, previous client or None). Only one tab streams into a
        session at a time — two tabs feeding the same recognizer would
        interleave their audio — so the newest one wins and the caller tells
        the previous one it was replaced.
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
        # Audio arriving while stopped (or from a tab that has been replaced)
        # is dropped. It used to be queued regardless, so a stopped session
        # could build up minutes of stale audio that the next Start then
        # processed first.
        client = self._audio_client
        if not self.is_running or client is None or client[0] != conn_id:
            return
        if not self._mode.startswith("browser"):
            return
        self._last_audio_at = time.time()
        self.audio_queue.put(data)
        self.touch()

    def _notify_audio_client(self, payload: dict):
        """Send a JSON control message to the streaming tab, from any thread."""
        client = self._audio_client
        if not client:
            return
        _, ws, loop = client
        try:
            asyncio.run_coroutine_threadsafe(ws.send_text(json.dumps(payload)), loop)
        except Exception:
            pass

    def _max_segment_ms(self) -> int:
        if self._engine != "whisper":
            return 0
        try:
            return int(float(self.settings.get("whisper_max_segment_s", 6.0)) * 1000)
        except (TypeError, ValueError):
            return 6000

    def make_vad(self) -> FastVAD:
        return FastVAD(
            threshold_db=self.settings.get("vad_threshold", -30.0),
            end_silence_ms=self.settings.get("vad_end_silence_ms", 300),
            noise_filter_threshold=self.settings.get("noise_filter_threshold", 0.0),
            max_segment_ms=self._max_segment_ms(),
            min_speech_ms=self.settings.get("vad_min_speech_ms", 200),
        )

    def _get_or_create_vad(self) -> FastVAD:
        if self.vad is None:
            self.vad = self.make_vad()
        return self.vad

    def _process_vosk(self, data: bytes):
        """
        Feed audio to Vosk. Noise preprocessing applied first so Vosk receives
        cleaner audio. Vosk's own endpointer handles segmentation.
        """
        if self.recognizer is None:
            # Engine was switched away from vosk (or we're mid-stop) while a
            # block was already in flight to this thread — drop it instead of
            # crashing on a None recognizer.
            return
        vad = self._get_or_create_vad()
        clean = vad.preprocess_block(data)
        self.vosk_audio_buffer.extend(clean)
        if self.recognizer.AcceptWaveform(clean):
            result = json.loads(self.recognizer.Result())
            text = result.get("text", "").strip()
            if text:
                self.logger.log(f"Recognized: {text}", level="info")
                self.result_queue.put(("final", text))
                self.last_audio_chunk = bytes(self.vosk_audio_buffer)
                self.vosk_audio_buffer.clear()
            # Empty final (silence) — let the fade timer clear display naturally
        elif self.settings.get("display_interim"):
            partial = json.loads(self.recognizer.PartialResult())
            partial_text = partial.get("partial", "").strip()
            if partial_text:
                self.result_queue.put(("interim", partial_text))

    def _process_vad_engine(self, data: bytes):
        """
        VAD + preprocessing pipeline for Whisper and Moonshine.
        process_chunk() handles both noise cleaning and segmentation internally.
        Moonshine receives clean preprocessed audio; Whisper receives clean segments.
        """
        vad = self._get_or_create_vad()

        if self._engine == "moonshine":
            # Moonshine has its own VAD — feed clean audio continuously
            clean = vad.preprocess_block(data)
            if self.moonshine_recognizer:
                self.moonshine_recognizer.add_audio(clean)
            return

        # Whisper: VAD segments + cleans in one pass. Finished segments go to
        # the ordered live worker (see live_whisper.py).
        worker = self.whisper_worker
        if worker is None:
            return
        rejected_before = vad.rejected
        for speech_bytes in vad.process_chunk(data):
            self.last_audio_chunk = speech_bytes
            worker.submit_final(speech_bytes)
            self._last_interim_at = time.monotonic()
        if vad.rejected != rejected_before:
            self.logger.log(
                "Ignored a short non-speech sound (knock/click) — not sent to Whisper",
                level="debug",
            )

        if self.settings.get("whisper_interim", True):
            self._last_interim_at = self.maybe_submit_interim(
                vad, worker, self._last_interim_at
            )

    @staticmethod
    def maybe_submit_interim(
        vad: FastVAD, worker: LiveWhisperWorker, last_at: float
    ) -> float:
        """
        Live partial caption for the utterance still in progress — only while
        the worker is otherwise idle, so it never delays a final. Returns the
        (possibly updated) time of the last interim request.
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

    def _apply_noise_filter(self, data: bytes) -> bytes:
        """Legacy shim — delegates to VAD's integrated preprocessor."""
        return self._get_or_create_vad().preprocess_block(data)

    def _clean_whisper_text(self, transcription: str) -> str:
        """Apply the hallucination/garbage filters; '' if the text should be dropped."""
        transcription = (transcription or "").strip()
        if not transcription or dots_or_stars(transcription):
            return ""
        if is_whisper_hallucination(transcription):
            self.logger.log(
                f"Blocked hallucination: {repr(transcription)}", level="debug"
            )
            return ""
        if not self.is_valid_transcription(transcription):
            self.logger.log("Discarded invalid transcription", level="debug")
            return ""
        return transcription

    def _whisper_transcribe(self, rec: WhisperRecognizer, audio: bytes, interim: bool) -> str:
        """LiveWhisperWorker's transcribe_fn."""

        def call():
            text = rec.transcribe(
                audio,
                language=self.settings.get("whisper_language"),
                # A late interim is useless — give up quickly and let the next one run.
                timeout=10 if interim else 30,
            )
            self._report("speech", rec.problem)
            return text

        return self._on_site_server(
            "whisper",
            call,
            # Words in progress never wait for a place, finished sentences do.
            wait=0 if interim else _SITE_WAIT_S,
        )

    def _whisper_final(self, text: str, audio: bytes, speaker: str | None = None):
        text = self._clean_whisper_text(text)
        if text:
            self.result_queue.put(("final", text, audio, speaker))

    def _whisper_interim(self, text: str, speaker: str | None = None):
        text = self._clean_whisper_text(text)
        if text and self.is_running:
            self.result_queue.put(("interim", text, None, speaker))

    def vosk_feed(self, recognizer, pcm: bytes, speaker: str):
        """Feed one Discord speaker's audio to their own Vosk recognizer."""
        if recognizer.AcceptWaveform(pcm):
            text = json.loads(recognizer.Result()).get("text", "").strip()
            if text:
                self.result_queue.put(("final", text, pcm, speaker))
        elif self.settings.get("display_interim"):
            partial = json.loads(recognizer.PartialResult()).get("partial", "").strip()
            if partial:
                self.result_queue.put(("interim", partial, None, speaker))

    def _drop_audio_backlog(self):
        """
        Keep recognition live if processing falls behind the incoming audio
        (e.g. a slow CPU running Vosk): rather than working through an
        ever-growing queue of old audio, drop the oldest blocks.
        """
        # Discord: one 20 ms block per speaker, so allow proportionally more.
        scale = self.discord.active_speakers if self.discord is not None else 1
        backlog = self.audio_queue.qsize()
        if backlog <= _AUDIO_BACKLOG_MAX_BLOCKS * scale:
            return
        dropped = 0
        while self.audio_queue.qsize() > _AUDIO_BACKLOG_KEEP_BLOCKS * scale:
            try:
                self.audio_queue.get_nowait()
                dropped += 1
            except queue.Empty:
                break
        now = time.monotonic()
        if now - self._last_backlog_warning > 10:
            self._last_backlog_warning = now
            self.logger.log(
                f"Audio processing fell behind — skipped {dropped} old audio "
                f"blocks to stay live",
                level="warning",
            )

    def process_audio_hardware(self):
        while self.is_running:
            try:
                discord = self.discord
                if discord is not None:
                    discord.tick()
                self._drop_audio_backlog()
                # Timeout matches blocksize (30ms) so we never wait longer than one block
                data = self.audio_queue.get(timeout=0.03)
                if isinstance(data, tuple):  # ("discord", user id, pcm)
                    if discord is not None:
                        discord.process(data[1], data[2])
                    continue
                if self._engine == "vosk":
                    self._process_vosk(data)
                else:
                    self._process_vad_engine(data)
            except queue.Empty:
                continue
            except Exception as exc:
                self.logger.log(f"Audio processing error: {exc}", level="error")

    # ── Recognition control ───────────────────────────────────────────────────
    def make_whisper_recognizer(self) -> WhisperRecognizer:
        """
        A Whisper client for the current settings. Low-latency mode means
        greedy decoding: beam search (beam 5 / best-of 5) is several times
        slower per request on most servers for a small accuracy gain — the
        wrong trade for live captions. Each Discord speaker gets its own
        client (and so its own HTTP connection).
        """
        s = self.effective_settings()
        low_latency = bool(s.get("whisper_low_latency", True))
        return WhisperRecognizer(
            host=s["whisper_host"],
            api_key=s.get("whisper_api_key") or None,
            model=s["whisper_model"],
            logger=self.logger,
            temperature=s["whisper_temperature"],
            best_of=1 if low_latency else s["whisper_best_of"],
            beam_size=1 if low_latency else s["whisper_beam_size"],
            patience=s["whisper_patience"],
            length_penalty=s["whisper_length_penalty"],
            suppress_tokens=s["whisper_suppress_tokens"],
            initial_prompt=s["whisper_initial_prompt"] or None,
            condition_on_previous_text=s[
                "whisper_condition_on_previous_text"
            ],
            temperature_increment_on_fallback=s[
                "whisper_temperature_increment_on_fallback"
            ],
            no_speech_threshold=s["whisper_no_speech_threshold"],
            logprob_threshold=s["whisper_logprob_threshold"],
            compression_ratio_threshold=s[
                "whisper_compression_ratio_threshold"
            ],
            endpoint_url=s.get("whisper_endpoint_url"),
            response_text_path=s.get("whisper_response_text_path"),
            http=self._http("whisper"),
        )

    def start_recognition(self, model_path: str | None, microphone_index=None) -> str:
        # Non-blocking: a rapid double-click on Start should be rejected
        # immediately rather than queue up and fire a second start while the
        # first is still loading a model.
        if not self._control_lock.acquire(timeout=0.1):
            return "⏳ Already starting or stopping — please wait a moment"
        try:
            refused = _claim_place(self)
            if refused:
                return refused
            if self.is_running:
                if self._mode.startswith("browser"):
                    # The page (re)attaches its browser audio on every Start
                    # click, so this is how you resume after a page reload.
                    return "✅ Already running — browser audio re-attached"
                return "⚠️ Already running — press Stop first"

            # Defensive: release any vosk model reference from a previous run
            # that wasn't cleanly stopped. Shouldn't happen given the
            # is_running guard + stop-before-start invariant, but a leaked
            # cache refcount would slowly starve RAM over time, so make sure
            # every start begins from a clean slate regardless.
            if self._vosk_model_path:
                _release_vosk_model(self._vosk_model_path)
                self._vosk_model_path = None
            self.model = None
            self.recognizer = None

            engine = self._engine = self.settings["recognition_engine"]
            self._mode = self.settings["audio_mode"]
            if self.visitor and self._mode == "hardware":
                return "❌ Pick your own microphone under “Listen to”."
            if self.settings.get("audio_mode") == "discord" and engine == "moonshine":
                msg = "❌ The Discord source works with Whisper or Vosk, not Moonshine"
                self.logger.log(msg, level="error")
                return msg

            if engine == "vosk":
                usable = [path for _, path in models_for(owner=not self.visitor)]
                if model_path not in usable:
                    model_path = usable[0] if usable and not model_path else None
                if not model_path:
                    msg = "❌ No Vosk model for this. Pick another one in Settings → Speech."
                    self.logger.log(msg, level="error")
                    return msg
                self.model = _acquire_vosk_model(model_path)
                self._vosk_model_path = model_path
                self.recognizer = KaldiRecognizer(self.model, 16000)
                self.recognizer.SetWords(True)
                self.whisper_recognizer = None
                self.moonshine_recognizer = None

            elif engine == "whisper":
                low_latency = bool(self.settings.get("whisper_low_latency", True))
                self.whisper_recognizer = self.make_whisper_recognizer()
                rec = self.whisper_recognizer
                self.whisper_worker = LiveWhisperWorker(
                    transcribe_fn=lambda audio, interim: self._whisper_transcribe(
                        rec, audio, interim
                    ),
                    on_final=self._whisper_final,
                    on_interim=self._whisper_interim,
                    logger=self.logger,
                )
                self._last_interim_at = 0.0
                self.recognizer = None
                self.model = None
                self.moonshine_recognizer = None
                self.logger.log(
                    "Whisper live mode: "
                    + ("greedy decoding" if low_latency else "beam search")
                    + (
                        ", interim captions on"
                        if self.settings.get("whisper_interim", True)
                        else ""
                    )
                    + f", max segment {self._max_segment_ms() / 1000:.0f}s",
                    level="info",
                )

            elif engine == "moonshine":
                if not _MOONSHINE_AVAILABLE:
                    msg = "❌ Moonshine is not installed. Run: pip install moonshine-voice"
                    self.logger.log(msg, level="error")
                    return msg
                self.moonshine_recognizer = MoonshineRecognizer(
                    language=self.settings["moonshine_language"],
                    cache_dir=self.settings["moonshine_cache_dir"],
                    on_result=self._moonshine_result,
                    logger=self.logger,
                )
                self.moonshine_recognizer.start()

            # Stop mic monitor if it was running — recognition provides the level now
            if self.is_monitoring:
                self.stop_mic_monitor()

            # Reset/recreate VAD with current settings
            if self.vad:
                self.vad.flush()
            self.vad = None
            self._get_or_create_vad()

            # Reset subtitle buffer for new session
            self.subtitles.clear()
            self.speaker_board.clear()

            # Start from live audio only — never from anything queued before.
            self._drain(self.audio_queue)

            self.stop_reason = None
            self.problems.clear()
            self._started_at = time.time()
            # Hardware: the watchdog expects callbacks from now on. Browser:
            # 0 = "no audio yet", which gets a longer grace period for the
            # permission prompt / screen-share picker.
            self._last_audio_at = (
                self._started_at if self.settings["audio_mode"] == "hardware" else 0.0
            )
            self.is_running = True
            self.state_seq += 1

            if self.settings["audio_mode"] == "discord":
                # The bot joins your voice channel; each speaker's audio
                # arrives separately (discord_pipeline.py). Blocks until the
                # bot has joined, or reports why it couldn't.
                self.discord = DiscordPipeline(self)
                self.process_thread = threading.Thread(
                    target=self.process_audio_hardware, daemon=True
                )
                self.process_thread.start()
                ok, msg = self.discord.start(
                    fake_wav=os.environ.get("VT_DISCORD_FAKE_WAV") or None
                )
                if not ok:
                    self.logger.log(msg, level="error")
                    self.stop_recognition(reason=msg)
                    return msg
            elif (
                self.settings["audio_mode"] == "hardware"
                and microphone_index is not None
            ):
                self.settings["microphone"] = microphone_index
                device_info = sd.query_devices(microphone_index, "input")
                self.logger.log(
                    f"Using hardware mic: {device_info['name']}", level="info"
                )
                # 16 kHz if the device supports it, else its own rate
                # resampled to 16 kHz (see audio_input.py). 30 ms blocks.
                self.stream = open_input_stream(
                    microphone_index, self.audio_callback, logger=self.logger
                )
                self.stream.start()
                msg = "✅ Listening"
            else:
                msg = "✅ Listening"

            if self.discord is None:
                self.process_thread = threading.Thread(
                    target=self.process_audio_hardware, daemon=True
                )
                self.process_thread.start()

            self.logger.log(msg, level="success")
            return msg

        except Exception as exc:
            msg = f"❌ Error starting recognition: {exc}"
            self.logger.log(msg, level="error")
            # Don't leave a half-started session "running" with no audio
            # source (e.g. the selected device no longer exists). The control
            # lock is an RLock, so this nested acquire is fine.
            if self.is_running:
                self.stop_recognition(reason=msg)
            return msg
        finally:
            self.starting = False
            self._control_lock.release()

    @staticmethod
    def _drain(q: queue.Queue):
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def minutes_left(self) -> float | None:
        """How long a visitor's session may still listen. None: no limit."""
        if not self.visitor or not POLICY.max_minutes or not self.is_running:
            return None
        return POLICY.max_minutes - (time.time() - self._started_at) / 60

    def check_audio_watchdog(self):
        """
        Stop the session if its audio source has gone away. Called about once
        a second by the global watchdog thread.

        A session with no audio source used to keep "running" forever — a
        server device that was unplugged just stopped invoking the callback,
        and a browser whose mic was disconnected (or whose tab was closed)
        just stopped sending. Now:
        - Server device: PortAudio calls back every 30 ms even in total
          silence, so no callbacks for a few seconds (or the stream going
          inactive) means the device is gone.
        - Browser: the page streams continuously, silence included, and
          reconnects on its own after a network blip — so no audio for
          `audio_watchdog_seconds` means the source really is gone.
        """
        if not self.is_running:
            return
        pt = getattr(self, "process_thread", None)
        if pt is not None and not pt.is_alive() and self.is_running:
            # Should never happen (the loop catches everything), but if the
            # audio-processing thread ever dies, audio would silently pile up
            # unprocessed. Start a new one.
            self.logger.log(
                "Audio processing thread stopped unexpectedly — restarting it",
                level="error",
            )
            self.process_thread = threading.Thread(
                target=self.process_audio_hardware, daemon=True
            )
            self.process_thread.start()
        if self.discord is not None:
            # Silence is normal for Discord (it only sends audio while someone
            # talks). The pipeline watches the bridge's heartbeat instead and
            # reconnects it if it froze or crashed; leaving the channel is
            # reported by the bridge itself.
            self.discord.check_health()
        if self.visitor and POLICY.max_minutes and self.minutes_left() <= 0:
            self.stop_recognition(
                reason=f"⏱️ Stopped after {POLICY.max_minutes} minutes, so others get a turn. "
                "Press Start to go on."
            )
            return
        try:
            timeout = float(self.settings.get("audio_watchdog_seconds", 8) or 0)
        except (TypeError, ValueError):
            timeout = 8.0
        if timeout <= 0:
            return
        now = time.time()
        reason = None
        if self._mode == "discord":
            pass  # handled above (check_health), independent of the timeout
        elif self._mode == "hardware":
            stream = self.stream
            if stream is not None and not stream.active:
                reason = "🔌 Audio device stopped (unplugged?). Stopped."
            elif now - self._last_audio_at > min(timeout, _HW_WATCHDOG_MAX_S):
                reason = "🔌 No audio from the input device (unplugged?). Stopped."
        else:
            if self._last_audio_at:
                silent_for = now - self._last_audio_at
                limit = timeout
            else:
                # Nothing received yet: allow for the mic permission prompt
                # or the screen-share picker.
                silent_for = now - self._started_at
                limit = max(timeout, _BROWSER_START_GRACE_S)
            if silent_for > limit:
                reason = (
                    f"🔌 No sound for {int(silent_for)} seconds (microphone unplugged, "
                    f"sharing stopped or page closed). Stopped."
                )
        if reason:
            self.stop_recognition(reason=reason)  # logs the reason

    def stop_recognition(self, reason: str | None = None) -> str:
        """
        Stop audio capture and unload all recognition models to free memory.
        Settings are fully preserved – pressing Start again will reload models.

        `reason` is shown in every open tab of this session; None means a
        normal user Stop.
        """
        # Blocking with a generous timeout: if Start is mid-way through loading
        # a big model, Stop should wait for that to finish and then unload it
        # cleanly, rather than race it. Better a brief wait than a crash.
        if not self._control_lock.acquire(timeout=30.0):
            return "⏳ Still starting — press Stop again in a moment"
        try:
            if not self.is_running and self.stream is None and self.recognizer is None:
                return "Already stopped"
            self.is_running = False
            self.stop_reason = reason
            self.state_seq += 1
            self._notify_audio_client(
                {"type": "stopped", "reason": reason or "⏹️ Stopped"}
            )

            # Stop hardware stream. abort() rather than stop(): stop() waits
            # for buffers to drain, which can hang on a device that has just
            # been unplugged.
            if self.stream:
                try:
                    self.stream.abort()
                except Exception:
                    pass
                try:
                    self.stream.close()
                except Exception:
                    pass
                self.stream = None

            # Give the processing thread a moment to see is_running=False and
            # exit its loop before we start deleting the objects it's using.
            pt = getattr(self, "process_thread", None)
            if pt and pt.is_alive() and pt is not threading.current_thread():
                pt.join(timeout=1.0)

            # Discord: leave the voice channel, finish each speaker's last line.
            if self.discord is not None:
                discord, self.discord = self.discord, None
                discord.stop()

            # Clear audio buffers
            self.vosk_audio_buffer.clear()
            self._drain(self.audio_queue)

            # Flush any speech the VAD was accumulating mid-utterance (Whisper only)
            if self.vad:
                leftover = self.vad.flush()
                if leftover and self.whisper_worker:
                    self.whisper_worker.submit_final(leftover)
                self.vad = None

            # Let the worker finish the last utterance (in the background, so
            # Stop returns immediately), then release it.
            if self.whisper_worker:
                threading.Thread(target=self.whisper_worker.close, daemon=True).start()
                self.whisper_worker = None

            # Unload Vosk model to free memory
            self._unload_vosk()

            # Unload Whisper
            self.whisper_recognizer = None

            # Stop Moonshine — its Transcriber.stop() fires on_line_completed for any open line
            if self.moonshine_recognizer:
                self.moonshine_recognizer.close()
                self.moonshine_recognizer = None

            self._whisper_translator = None

            gc.collect()

            msg = reason or "⏹️ Stopped"
            self.logger.log(msg, level="warning" if reason else "success")
            return msg
        finally:
            self._control_lock.release()

    def _unload_vosk(self):
        """
        Release this session's KaldiRecognizer (always exclusive to this
        session — cheap) and its reference to the shared Vosk Model (only
        actually unloaded from RAM once every session using that same model
        path has stopped — see _release_vosk_model).
        """
        if self.recognizer:
            try:
                del self.recognizer
            except Exception:
                pass
            self.recognizer = None
        if self.model:
            _release_vosk_model(self._vosk_model_path)
            self.model = None
            self._vosk_model_path = None
        for _ in range(3):
            gc.collect()

    # ── Display ───────────────────────────────────────────────────────────────
    def _update_display_loop(self):
        while self.display_running:
            try:
                item = self.result_queue.get(timeout=0.5)  # wakes at once for a result
                result_type, text = item[0], item[1]
                if result_type == "stop":
                    break
                speaker = item[3] if len(item) > 3 else None
                if result_type == "final":
                    self._note(text, speaker)
                if speaker is not None:
                    # Discord: one caption row per speaker. Recognized text
                    # shows immediately; the translation fills in later.
                    if result_type == "final":
                        self.speaker_board.add(speaker, text, "")
                        if self.settings["enable_translation"]:
                            self._translate_queue.put(
                                (text, item[2], f"speaker:{speaker}")
                            )
                    elif result_type == "interim":
                        self.speaker_board.set_interim(speaker, text)
                    continue
                if result_type == "final":
                    audio = (
                        item[2] if len(item) > 2 else None
                    ) or self.last_audio_chunk
                    if not self.settings["enable_translation"]:
                        self.subtitles.add(text, "")
                    elif self.subtitles.mode == "instant":
                        # Show the recognized text now; the translation is
                        # filled in when it's ready (_translate_loop).
                        self.subtitles.add(text, "")
                        self._translate_queue.put((text, audio, "instant"))
                    else:
                        # Buffered mode pairs recognized+translated as one
                        # chunk, so it has to wait for the translation.
                        self._translate_queue.put((text, audio, "buffered"))
                elif result_type == "interim" and (
                    self.settings.get("display_interim")
                    or self.settings.get("recognition_engine") == "whisper"
                ):
                    self.subtitles.set_interim(text)
            except queue.Empty:
                if not self.display_running:
                    break
            except Exception as exc:
                if self.display_running:
                    self.logger.log(f"Display loop error: {exc}", level="error")

    def _translate_loop(self):
        """Translate finals off the display thread, in order."""
        while self.display_running:
            self._translating = False
            try:
                item = self._translate_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            text, audio, mode = item
            self._translating = True
            if mode.startswith("speaker:"):
                uid = mode.split(":", 1)[1]
                # Skip lines this speaker has already replaced — with many
                # people talking, a slow translator would otherwise fall
                # further and further behind.
                if not self.speaker_board.is_current(uid, text):
                    continue
                try:
                    translated = self._translate(text, audio)
                except Exception as exc:
                    self.logger.log(f"Translation error: {exc}", level="error")
                    translated = ""
                self._note_translation(text, translated)
                self.speaker_board.set_translation(uid, text, translated)
                continue
            if mode == "instant":
                # Only the newest line is on screen in instant mode — if the
                # translator fell behind, skip straight to the latest line
                # instead of translating text nobody will see.
                while True:
                    try:
                        newer = self._translate_queue.get_nowait()
                    except queue.Empty:
                        break
                    if newer is None:
                        return
                    if newer[2] != "instant":
                        self._translate_queue.put(newer)
                        break
                    text, audio, mode = newer
            try:
                translated = self._translate(text, audio)
            except Exception as exc:
                self.logger.log(f"Translation error: {exc}", level="error")
                translated = ""
            self._note_translation(text, translated)
            if mode == "instant":
                self.subtitles.set_translation(text, translated)
            else:
                self.subtitles.add(text, translated)

    def _get_whisper_translator(self) -> WhisperRecognizer:
        # Reused between lines so its HTTP connection stays open (a new
        # client per line meant a new TCP/TLS handshake every time).
        if self._whisper_translator is None:
            s = self.effective_settings()
            self._whisper_translator = WhisperRecognizer(
                host=s.get("whisper_translate_host"),
                api_key=s.get("whisper_translate_api_key") or None,
                model=s.get("whisper_translate_model"),
                logger=self.logger,
                temperature=s["whisper_translate_temperature"],
                best_of=s["whisper_translate_best_of"],
                beam_size=s["whisper_translate_beam_size"],
                patience=s["whisper_translate_patience"],
                length_penalty=s["whisper_translate_length_penalty"],
                suppress_tokens=s["whisper_translate_suppress_tokens"],
                initial_prompt=s["whisper_translate_initial_prompt"]
                or None,
                condition_on_previous_text=s[
                    "whisper_translate_condition_on_previous_text"
                ],
                temperature_increment_on_fallback=s[
                    "whisper_translate_temperature_increment_on_fallback"
                ],
                no_speech_threshold=s[
                    "whisper_translate_no_speech_threshold"
                ],
                logprob_threshold=s["whisper_translate_logprob_threshold"],
                compression_ratio_threshold=s[
                    "whisper_translate_compression_ratio_threshold"
                ],
                endpoint_url=s.get("whisper_translate_endpoint_url"),
                response_text_path=s.get(
                    "whisper_translate_response_text_path"
                ),
                http=self._http("whisper_translate"),
            )
        return self._whisper_translator

    def _translate(self, text: str, audio: bytes | None = None) -> str:
        """Translate text the chosen way. "" when it fails: the page says why, the captions go on."""
        try:
            translated = self._translate_now(text, audio or self.last_audio_chunk)
        except NotTranslated as exc:
            self._report("translation", str(exc))
            return ""
        except Exception as exc:
            self.logger.log(f"Translation error: {exc}", level="error")
            self._report("translation", "The translation failed. The log says why.")
            return ""
        if translated:
            self._report("translation", None)
        return translated

    def _translate_now(self, text: str, audio: bytes | None) -> str:
        mode = self.settings.get("translation_mode")
        if mode == "whisper" and audio:
            whisper = self._get_whisper_translator()

            def call():
                result = whisper.translate(audio)
                if whisper.problem:
                    raise NotTranslated(whisper.problem)
                return result

            return self._on_site_server("whisper_translate", call)
        if mode == "argos":
            if not self.argos_translator:
                raise NotTranslated("Argos isn't installed on this server.")
            return self.argos_translator.translate(
                text,
                self.settings.get("argos_source_lang"),
                self.settings.get("argos_target_lang"),
            )
        if mode in ("ai", "libretranslate"):
            service = TranslationService(
                self.effective_settings(), self.logger, http=self._http(mode)
            )
            return self._on_site_server(
                mode,
                lambda: service.translate(
                    text,
                    self.settings["source_language"].split("-")[0],
                    self.settings["target_language"],
                ),
            )
        return ""

    def get_display_html(self, recognized_text: str, translated_text: str) -> str:
        alignment_map = {"left": "flex-start", "center": "center", "right": "flex-end"}
        base_style = f"font-family:{self._get_font_family_css()};white-space:pre-wrap;"
        rec_outline = self._get_outline_css(
            self.settings.get("outline_width", 0),
            self.settings.get("outline_color", "#000000"),
        )
        trans_outline = self._get_outline_css(
            self.settings.get("translated_outline_width", 0),
            self.settings.get("translated_outline_color", "#000000"),
        )

        def line_div(text, size, color, outline):
            return (
                f'<div style="font-size:{size}px;color:{color};{base_style}{outline}">'
                f"{html.escape(text)}</div>"
            )

        parts = []
        if (
            self.settings["enable_translation"]
            and self.settings["translation_position"] == "before"
            and translated_text
        ):
            parts.append(
                line_div(
                    translated_text,
                    self.settings["translated_font_size"],
                    self.settings["translated_color"],
                    trans_outline,
                )
            )
        if recognized_text:
            parts.append(
                line_div(
                    recognized_text,
                    self.settings["recognized_font_size"],
                    self.settings["recognized_color"],
                    rec_outline,
                )
            )
        if (
            self.settings["enable_translation"]
            and self.settings["translation_position"] == "after"
            and translated_text
        ):
            parts.append(
                line_div(
                    translated_text,
                    self.settings["translated_font_size"],
                    self.settings["translated_color"],
                    trans_outline,
                )
            )

        # The frame (background) always stays; only the .vt-lines block
        # fades. When the text goes empty the page's JS fades the block that
        # is already on screen instead of swapping in an empty one, so the
        # text and its outline disappear together (see vtRender).
        font_face = self._get_font_face_css()
        valign = self._VERTICAL_MAP.get(
            self.settings.get("vertical_alignment", "middle"), "center"
        )
        box = self._box_css()
        body = "".join(parts)
        if box and body:
            body = f'<div style="{box}max-width:100%">{body}</div>'
        return (
            f"<style>{font_face}</style>"
            f'<div style="display:flex;flex-direction:column;justify-content:{valign};'
            f'padding:20px;background-color:{self._area_bg()};min-height:200px;">'
            f'<div class="vt-lines" style="transition:opacity 0.5s;opacity:1;display:flex;'
            f"flex-direction:column;align-items:{alignment_map[self.settings['text_alignment']]};"
            f"text-align:{self.settings['text_alignment']};\">" + body + "</div></div>"
        )

    def speaker_mode(self) -> bool:
        mode = self._mode if self.is_running else self.settings.get("audio_mode")
        return mode == "discord"

    def get_speaker_rows(self) -> list[dict]:
        rows = self.speaker_board.get_display()
        if not self.settings["enable_translation"]:
            for r in rows:
                r["tra"] = ""
        return rows

    def get_speaker_display_html(self, rows: list[dict]) -> str:
        """In-app preview for the Discord source: one row per speaker."""
        s = self.settings
        halign = s.get("text_alignment", "center")
        align_items = {"left": "flex-start", "center": "center", "right": "flex-end"}[
            halign
        ]
        valign = self._VERTICAL_MAP.get(s.get("vertical_alignment", "middle"), "center")
        family = self._get_font_family_css()
        rec_outline = self._get_outline_css(
            s.get("outline_width", 0), s.get("outline_color", "#000000")
        )
        tra_outline = self._get_outline_css(
            s.get("translated_outline_width", 0),
            s.get("translated_outline_color", "#000000"),
        )
        avatar_px = max(24, int(s["recognized_font_size"] * 1.4))
        direction = "row-reverse" if s.get("discord_avatar_side") == "right" else "row"
        out = []
        for r in rows:
            name = (
                f'<div style="font-size:{max(10, int(s["translated_font_size"] * 0.8))}px;'
                f'color:{s["translated_color"]};opacity:.85;{tra_outline}">{html.escape(r["name"])}</div>'
                if s.get("discord_show_names", True)
                else ""
            )
            rec = (
                f'<div style="font-size:{s["recognized_font_size"]}px;color:{s["recognized_color"]};'
                f'{rec_outline}">{html.escape(r["rec"])}</div>'
            )
            tra = (
                f'<div style="font-size:{s["translated_font_size"]}px;color:{s["translated_color"]};'
                f'{tra_outline}">{html.escape(r["tra"])}</div>'
                if r["tra"]
                else ""
            )
            lines = (
                tra + rec if s.get("translation_position") == "before" else rec + tra
            )
            avatar = (
                f'<img src="{html.escape(r["avatar"])}" style="width:{avatar_px}px;height:{avatar_px}px;'
                f'border-radius:50%;flex:none;object-fit:cover">'
                if r["avatar"]
                else f'<div style="width:{avatar_px}px;height:{avatar_px}px;border-radius:50%;'
                f'flex:none;background:#5C398E"></div>'
            )
            out.append(
                f'<div style="display:flex;flex-direction:{direction};align-items:center;gap:12px;'
                f"margin:6px 0;text-align:{halign};font-family:{family};white-space:pre-wrap;"
                f'{self._box_css(radius=16, padding="8px 14px")}">'
                f"{avatar}<div>{name}{lines}</div></div>"
            )
        return (
            f"<style>{self._get_font_face_css()}</style>"
            f'<div style="display:flex;flex-direction:column;justify-content:{valign};'
            f'padding:20px;background-color:{self._area_bg()};min-height:200px;">'
            f'<div class="vt-lines" style="transition:opacity 0.5s;opacity:1;display:flex;'
            f'flex-direction:column;align-items:{align_items};">'
            + "".join(out)
            + "</div></div>"
        )

    def get_current_display(self):
        if self.speaker_mode():
            rows = self.get_speaker_rows()
            rec = "\n".join(f"{r['name']}: {r['rec']}" for r in rows)
            trans = "\n".join(f"{r['name']}: {r['tra']}" for r in rows if r["tra"])
            return self.get_speaker_display_html(rows), rec, trans
        rec, trans = self.subtitles.get_display()
        if not self.settings["enable_translation"]:
            trans = ""
        return (
            self.get_display_html(rec, trans),
            rec,
            trans,
        )

    def update_logs(self):
        return self.logger.get_recent_logs(50)

    # ── Display HTML ──────────────────────────────────────────────────────────
    def _get_font_family_css(self) -> str:
        if self.settings.get("custom_font"):
            font_name = Path(self.settings["custom_font"]).stem.replace(" ", "_")
            return f"'{font_name}', {self.settings['font_family']}"
        return self.settings["font_family"]

    def _get_font_face_css(self) -> str:
        custom_font = self.settings.get("custom_font")
        if not custom_font:
            return ""
        font_name = Path(custom_font).stem.replace(" ", "_")
        return (
            f"@font-face {{font-family:'{font_name}';"
            f"src:url('/fonts/{custom_font}') format('truetype');"
            f"font-weight:normal;font-style:normal;}}"
        )

    def _bg_color(self) -> str:
        """background_color with background_opacity applied, as CSS."""
        color = str(self.settings.get("background_color") or "#000000").strip()
        try:
            alpha = (
                max(0, min(100, int(self.settings.get("background_opacity", 100))))
                / 100
            )
        except (TypeError, ValueError):
            alpha = 1.0
        m = re.fullmatch(r"#?([0-9a-fA-F]{6})([0-9a-fA-F]{2})?", color)
        if not m:
            return color  # rgba()/named colours: use as given
        r, g, b = (int(m.group(1)[i : i + 2], 16) for i in (0, 2, 4))
        if m.group(2):
            alpha *= int(m.group(2), 16) / 255
        return f"rgba({r},{g},{b},{alpha:.3g})"

    def _text_box_mode(self) -> bool:
        return self.settings.get("background_mode") == "text"

    def _area_bg(self) -> str:
        """Background of the whole popout/preview area."""
        return "transparent" if self._text_box_mode() else self._bg_color()

    def _box_css(self, radius: int = 10, padding: str = "8px 16px") -> str:
        """Background box behind text (only in 'behind text only' mode)."""
        if not self._text_box_mode():
            return ""
        return (
            f"background:{self._bg_color()};padding:{padding};"
            f"border-radius:{radius}px;box-sizing:border-box;"
        )

    def _get_outline_css(self, width: int, color: str) -> str:
        if width == 0:
            return ""
        offsets = [
            f"{dx}px {dy}px 0 {color}"
            for dx in range(-width, width + 1)
            for dy in range(-width, width + 1)
            if not (dx == 0 and dy == 0)
        ]
        return "text-shadow: " + ", ".join(offsets) + ";"

    def get_display(self) -> tuple[str, str]:
        """Return (recognized, translated) for the current render frame."""
        with self._lock:
            now = time.time()

            if self.mode == "instant":
                if self._last_add == 0.0:
                    return "", ""
                if self._cur_rec or self._cur_trans:
                    if now - self._last_add <= self.fade_timeout:
                        rec = self._cur_rec if self._cur_rec else self._last_final_rec
                        trans = (
                            self._cur_trans
                            if self._cur_trans
                            else self._last_final_trans
                        )
                        return rec, trans
                return "", ""

            # ========== BUFFERED MODE ==========
            # First, check if current text's hold time has expired
            if self._cur_rec or self._cur_trans:
                if now >= self._show_until:
                    # Current text has expired - clear it
                    self._cur_rec = ""
                    self._cur_trans = ""
                    # If no more queued sentences, return empty
                    if not self._rec_queue:
                        return "", ""

            # If we have queued sentences, show the next chunk (only if nothing is currently showing)
            if self._rec_queue and not self._cur_rec and not self._cur_trans:
                rec_lines, trans_lines = [], []
                for _ in range(min(self.max_lines, len(self._rec_queue))):
                    rec_lines.append(self._rec_queue.pop(0))
                    if self._trans_queue:
                        trans_lines.append(self._trans_queue.pop(0))

                self._cur_rec = ", ".join(rec_lines)
                self._cur_trans = ", ".join(trans_lines)
                text_length = len(self._cur_rec)
                hold = max(text_length / self.cps, 2.5)  # Minimum 2.5 seconds
                self._show_until = now + hold
                return self._cur_rec, self._cur_trans

            # Return current text if it exists (and not expired, because expired would have been cleared above)
            if self._cur_rec or self._cur_trans:
                return self._cur_rec, self._cur_trans

            return "", ""

    _VERTICAL_MAP = {"top": "flex-start", "middle": "center", "bottom": "flex-end"}

    def popout_style_key(self) -> str:
        """Changes whenever anything baked into the popout page changes, so an
        open popout (e.g. an OBS browser source) reloads itself to pick up new
        styling instead of needing a manual refresh."""
        return hashlib.md5(self.generate_popout_html().encode()).hexdigest()[:12]

    def generate_speaker_popout_html(self) -> str:
        """
        Popout for the Discord source: one row per speaker (avatar, name,
        caption, translation), stacked vertically. Rows appear and fade out
        independently; a row keeps its text while fading and is removed only
        once the fade has finished.
        """
        s = self.settings
        halign = s.get("text_alignment", "center")
        align_items = {"left": "flex-start", "center": "center", "right": "flex-end"}[
            halign
        ]
        valign = self._VERTICAL_MAP.get(s.get("vertical_alignment", "middle"), "center")
        family = self._get_font_family_css()
        rec_outline = self._get_outline_css(
            s.get("outline_width", 0), s.get("outline_color", "#000000")
        )
        tra_outline = self._get_outline_css(
            s.get("translated_outline_width", 0),
            s.get("translated_outline_color", "#000000"),
        )
        avatar_px = max(24, int(s["recognized_font_size"] * 1.4))
        direction = "row-reverse" if s.get("discord_avatar_side") == "right" else "row"
        show_names = "true" if s.get("discord_show_names", True) else "false"
        tra_first = "true" if s.get("translation_position") == "before" else "false"
        return (
            f'<!DOCTYPE html><html><head><title>Display</title><meta charset="UTF-8">'
            f"<style>{self._get_font_face_css()}"
            f"body,html{{margin:0;padding:0;width:100vw;height:100vh;overflow:hidden;"
            f"background:{self._area_bg()};}}"
            f"body{{display:flex;flex-direction:column;justify-content:{valign};}}"
            f"#list{{box-sizing:border-box;width:100%;padding:20px;display:flex;"
            f"flex-direction:column;align-items:{align_items}}}"
            f".row{{display:flex;flex-direction:{direction};align-items:center;gap:14px;"
            f"margin:8px 0;max-width:100%;transition:opacity 0.5s;opacity:1;"
            f"{self._box_css(radius=16, padding='8px 14px')}}}"
            f".row.fade{{opacity:0}}"
            f".avatar{{width:{avatar_px}px;height:{avatar_px}px;border-radius:50%;flex:none;"
            f"object-fit:cover;background:#5C398E;color:#fff;display:flex;align-items:center;"
            f"justify-content:center;font:bold {avatar_px // 2}px sans-serif}}"
            f".body{{min-width:0;text-align:{halign};font-family:{family};white-space:pre-wrap}}"
            f".body>div{{margin:2px 0}}.body>div:empty{{display:none}}"
            f".name{{font-size:{max(10, int(s['translated_font_size'] * 0.8))}px;"
            f"color:{s['translated_color']};opacity:.85;{tra_outline}}}"
            f".rec{{font-size:{s['recognized_font_size']}px;color:{s['recognized_color']};{rec_outline}}}"
            f".tra{{font-size:{s['translated_font_size']}px;color:{s['translated_color']};{tra_outline}}}"
            f"</style>"
            f"<script>"
            f"const SHOW_NAMES={show_names},TRA_FIRST={tra_first};"
            f"let key=null;const rows=new Map();"
            f"function el(tag,cls){{const e=document.createElement(tag);e.className=cls;return e}}"
            f"function setText(e,t){{if(e.textContent!==t)e.textContent=t}}"
            f"function avatar(r){{let a;"
            f'if(r.avatar){{a=el("img","avatar");a.src=r.avatar;a.alt=""}}'
            f'else{{a=el("div","avatar");a.textContent=(r.name||"?").charAt(0).toUpperCase()}}'
            f"return a}}"
            f'function makeRow(r){{const row=el("div","row fade");row.dataset.id=r.id;'
            f'const body=el("div","body");row._name=el("div","name");row._rec=el("div","rec");'
            f'row._tra=el("div","tra");body.append(row._name);'
            f"if(TRA_FIRST)body.append(row._tra,row._rec);else body.append(row._rec,row._tra);"
            f"row._avatar=avatar(r);row._src=r.avatar;row.append(row._avatar,body);return row}}"
            f"async function update(){{try{{"
            f'const res=await fetch("/popout_data/{self.popout_id}",{{cache:"no-store"}});'
            f"if(!res.ok)return;const d=await res.json();"
            f"if(d.style_key){{if(key===null)key=d.style_key;"
            f"else if(d.style_key!==key){{location.reload();return}}}}"
            f'const list=document.getElementById("list"),seen=new Set();'
            f"for(const r of (d.speakers||[])){{seen.add(r.id);let row=rows.get(r.id);"
            f"if(!row){{row=makeRow(r);rows.set(r.id,row);list.append(row);"
            f'requestAnimationFrame(()=>requestAnimationFrame(()=>row.classList.remove("fade")))}}'
            f'else row.classList.remove("fade");'
            f"if(r.avatar&&row._src!==r.avatar){{const a=avatar(r);row._avatar.replaceWith(a);"
            f"row._avatar=a;row._src=r.avatar}}"
            f'setText(row._name,SHOW_NAMES?(r.name||""):"");setText(row._rec,r.rec||"");'
            f'setText(row._tra,r.tra||"")}}'
            f'for(const [id,row] of rows)if(!seen.has(id))row.classList.add("fade")'
            f"}}catch(e){{}}}}"
            f'document.addEventListener("DOMContentLoaded",()=>{{'
            f'document.getElementById("list").addEventListener("transitionend",e=>{{'
            f'const row=e.target;if(row.classList&&row.classList.contains("row")&&'
            f'row.classList.contains("fade")){{row.remove();rows.delete(row.dataset.id)}}}});'
            f"update();setInterval(update,150)}});"
            f'</script></head><body><div id="list"></div></body></html>'
        )

    def generate_popout_html(self) -> str:
        if self.speaker_mode():
            return self.generate_speaker_popout_html()
        halign = self.settings.get("text_alignment", "center")
        valign = self._VERTICAL_MAP.get(
            self.settings.get("vertical_alignment", "middle"), "center"
        )
        font_face = self._get_font_face_css()
        font_family = self._get_font_family_css()
        rec_outline = self._get_outline_css(
            self.settings.get("outline_width", 0),
            self.settings.get("outline_color", "#000000"),
        )
        trans_outline = self._get_outline_css(
            self.settings.get("translated_outline_width", 0),
            self.settings.get("translated_outline_color", "#000000"),
        )
        # Fading is driven by the server (the text comes back empty once the
        # fade timeout / buffered hold is over). When that happens the page
        # keeps the old text on screen and fades the whole block — text,
        # outline and spacing together — and only empties it once the fade
        # has finished. It used to blank the text instantly and then fade an
        # empty container separately, which looked like a leftover box.
        # Empty lines are hidden so they don't leave a gap either.
        return (
            f'<!DOCTYPE html><html><head><title>Display</title><meta charset="UTF-8">'
            f"<style>{font_face}"
            f"body,html{{margin:0;padding:0;width:100vw;height:100vh;overflow:hidden;"
            f"background:{self._area_bg()};}}"
            f"body{{display:flex;flex-direction:column;justify-content:{valign};}}"
            f".box{{display:inline-block;max-width:100%;vertical-align:top;{self._box_css()}}}"
            + (".box>div{margin:4px 0}" if self._text_box_mode() else "")
            + f".container{{box-sizing:border-box;padding:20px;width:100%;"
            f"text-align:{halign};transition:opacity 0.5s;opacity:1}}"
            f".container.fade{{opacity:0}}"
            f".rec,.tra{{margin:10px 0;font-family:{font_family};white-space:pre-wrap}}"
            f".rec:empty,.tra:empty{{display:none}}"
            f".rec{{font-size:{self.settings['recognized_font_size']}px;"
            f"color:{self.settings['recognized_color']};{rec_outline}}}"
            f".tra{{font-size:{self.settings['translated_font_size']}px;"
            f"color:{self.settings['translated_color']};{trans_outline}}}"
            f"</style>"
            f"<script>"
            f"let key=null;"
            f"const $=id=>document.getElementById(id);"
            f"async function update(){{try{{"
            f'const r=await fetch("/popout_data/{self.popout_id}",{{cache:"no-store"}});'
            f"if(!r.ok)return;const d=await r.json();"
            f"if(d.style_key){{if(key===null)key=d.style_key;"
            f"else if(d.style_key!==key){{location.reload();return}}}}"
            f'const rec=d.recognized||"",tra=d.translated||"";'
            f'const c=$("c");'
            f"if(rec||tra){{"
            f'if($("r").textContent!==rec)$("r").textContent=rec;'
            f'if($("t").textContent!==tra)$("t").textContent=tra;'
            f'c.classList.remove("fade")'
            f'}}else c.classList.add("fade")'
            f"}}catch(e){{}}}}"
            f'document.addEventListener("DOMContentLoaded",()=>{{'
            f'$("c").addEventListener("transitionend",()=>{{'
            f'if($("c").classList.contains("fade")){{$("r").textContent="";$("t").textContent=""}}}});'
            f"update();setInterval(update,150)}});"
            f"</script>"
            f"</head><body>"
            f'<div id="c" class="container fade"><div class="box">'
            + (
                '<div id="t" class="tra"></div><div id="r" class="rec"></div>'
                if self.settings.get("translation_position") == "before"
                else '<div id="r" class="rec"></div><div id="t" class="tra"></div>'
            )
            + "</div></div></body></html>"
        )

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    def close(self):
        """Full cleanup: stop recognition, stop monitor, stop display thread."""
        if self.is_running:
            self.stop_recognition()
        if self.is_monitoring:
            self.stop_mic_monitor()

        self.display_running = False
        self._translate_queue.put(None)
        if self.display_thread and self.display_thread.is_alive():
            try:
                self.result_queue.put(("stop", ""))
                self.display_thread.join(timeout=2.0)
            except Exception:
                pass

        # Drain queues
        for q in (self.result_queue, self.audio_queue):
            self._drain(q)

        self.argos_translator = None
        gc.collect()
        if not self.visitor:
            print(f"[SESSION CLOSED] {self.slug}")

    def deactivate_session(self):
        self.session_active = False
        self.close()

    def touch(self):
        """Mark this session as recently active (used by the idle reaper)."""
        self.last_active = time.time()


# ── Global helpers ────────────────────────────────────────────────────────────
def get_available_models() -> list[tuple[str, str]]:
    """
    Scan vosk_models/ for anything that actually looks like a real Vosk
    model directory — not just any subdirectory. Every genuine Vosk model
    (small, big, or lgraph variant) contains at least one of a handful of
    well-known subfolders; without this check, a stray "temp" download
    folder, a partial/failed extraction, or an unrelated folder someone
    drops in there would show up as a selectable model and crash Vosk's
    Model() constructor the moment anyone actually picked it.
    """
    models_dir = Path("vosk_models")
    models_dir.mkdir(exist_ok=True)
    model_markers = ("am", "conf", "graph", "ivector", "rescore")
    results = []
    for item in sorted(models_dir.iterdir()):
        if not item.is_dir() or item.name.startswith(".") or item.name == "temp":
            continue
        if any((item / marker).exists() for marker in model_markers):
            results.append((item.name, str(item)))
    return results


def get_microphones() -> list[tuple[str, int]]:
    try:
        devices = sd.query_devices()
        return [
            (f"[ID:{i}] {d['name']}", i)
            for i, d in enumerate(devices)
            if d["max_input_channels"] > 0
        ]
    except Exception:
        return []


def _folder_mb(path: str) -> float:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6


def models_for(owner: bool) -> list[tuple[str, str]]:
    """The Vosk models this person may load. Visitors get the ones that fit in memory."""
    models = get_available_models()
    if owner or not POLICY.max_model_mb:
        return models
    return [m for m in models if _folder_mb(m[1]) <= POLICY.max_model_mb]


# ── Shared Vosk model cache ───────────────────────────────────────────────────
# Vosk's own API is explicitly designed for this: one Model (the large,
# memory-heavy object — hundreds of MB to a few GB depending on which model)
# can back many independent KaldiRecognizer instances at once, safely, across
# threads. Previously every session called Model(model_path) itself, so two
# sessions using the *same* model path loaded it into RAM twice, three
# sessions loaded it three times, etc. This cache loads each distinct model
# path once and hands out a refcounted reference; the Model is only actually
# freed once every session using it has stopped. Whisper (remote API) and
# Moonshine (small ONNX models with per-session streaming state that can't be
# shared) aren't included — see RECOGNITION_QUALITY.md / MODEL_SHARING.md.
_VOSK_MODEL_LOCK = threading.Lock()
_VOSK_MODEL_CACHE: dict[str, dict] = (
    {}
)  # model_path -> {"model": Model, "refcount": int}


def _acquire_vosk_model(model_path: str) -> Model:
    with _VOSK_MODEL_LOCK:
        entry = _VOSK_MODEL_CACHE.get(model_path)
        if entry is None:
            print(f"[VOSK] Loading model '{model_path}' (first session to use it)")
            entry = {"model": Model(model_path), "refcount": 0}
            _VOSK_MODEL_CACHE[model_path] = entry
        entry["refcount"] += 1
        print(f"[VOSK] '{model_path}' now shared by {entry['refcount']} session(s)")
        return entry["model"]


def _release_vosk_model(model_path: str | None):
    if not model_path:
        return
    with _VOSK_MODEL_LOCK:
        entry = _VOSK_MODEL_CACHE.get(model_path)
        if entry is None:
            return
        entry["refcount"] -= 1
        if entry["refcount"] <= 0:
            print(f"[VOSK] Unloading '{model_path}' — no sessions using it anymore")
            del _VOSK_MODEL_CACHE[model_path]
            # The cache's reference to entry["model"] is gone; once this
            # session's own self.model reference is cleared too (right after
            # this call, in _unload_vosk), nothing references the underlying
            # C++ object anymore and it's freed on the next gc.collect().
        else:
            print(
                f"[VOSK] '{model_path}' still shared by {entry['refcount']} "
                f"other session(s) — not unloading"
            )


def _source_ended_reason(detail: str) -> str:
    detail = re.sub(r"[^\w .,:'()-]", "", str(detail or ""))[:80]
    return "🔌 The sound stopped" + (f" ({detail})" if detail else "") + "."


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
    for service in ("whisper", "whisper_translate", "ai", "libretranslate"):
        host = main[f"{service}_host"]
        if host and host != DEFAULTS[f"{service}_host"] or main.get(f"{service}_endpoint_url"):
            found.add(service)
    return found


def visitor_start() -> dict:
    """
    What a new visitor begins with: the owner's choices for engine, languages
    and look, this site's servers, and their own microphone. No address, key
    or prompt is copied.
    """
    s = main_settings()
    private = {k for keys in SERVICES.values() for k in keys}
    start = {
        k: v for k, v in s.items()
        if k in DEFAULTS and k not in private and k not in OWNER_KEYS
        and k not in SECRET_KEYS and not k.startswith("discord_")
    }
    offered = site_services()
    for service in SERVICES:
        start[f"{service}_server"] = "site" if service in offered else "own"
    if start["recognition_engine"] == "whisper" and "whisper" not in offered:
        start["recognition_engine"] = "vosk"
    if start["translation_mode"] in SERVICES and start["translation_mode"] not in offered:
        start["translation_mode"] = "argos"
    if start["translation_mode"] == "whisper" and "whisper_translate" not in offered:
        start["translation_mode"] = "argos"
    start["audio_mode"] = "browser_mic"
    if start["vosk_model"] not in {path for _, path in models_for(owner=False)}:
        start["vosk_model"] = ""
    return start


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


def get_or_create_app(slug: str, visitor: bool | None = None, ip: str = "",
                      visitor_id: str = "") -> VoiceTranslatorApp:
    """The session called `slug`. `visitor`: who is making it, if it's new
    (None: as it was saved)."""
    with SESSION_LOCK:
        app = SESSION_APPS.get(slug)
        if app is None:
            if visitor is None:
                visitor = POLICY.public and slug != DEFAULT_SLUG and bool(saved_visitor(slug))
            elif not visitor:
                # The owner opening a visitor's saved session doesn't make it theirs.
                visitor = POLICY.public and bool(saved_visitor(slug))
            if visitor:
                count = sum(a.visitor for a in SESSION_APPS.values())
                if POLICY.max_sessions and count >= POLICY.max_sessions:
                    raise TooBusy
            app = SESSION_APPS[slug] = VoiceTranslatorApp(
                slug, visitor=visitor, ip=ip, visitor_id=visitor_id)
            if not visitor:
                print(f"[NEW SESSION] {slug} | Total: {len(SESSION_APPS)}")
        if ip and not app.is_running:
            app.ip = ip
    app.touch()
    return app


def listeners() -> int:
    """Visitor sessions that are listening now."""
    with SESSION_LOCK:
        return sum(a.visitor and (a.is_running or a.starting) for a in SESSION_APPS.values())


_PLACES_LOCK = threading.Lock()


def _claim_place(app: VoiceTranslatorApp) -> str | None:
    """Take one of the places for visitors, or say why there is none."""
    with _PLACES_LOCK:
        if app.visitor and not app.is_running:
            with SESSION_LOCK:
                busy = [a for a in SESSION_APPS.values()
                        if a.visitor and a is not app and (a.is_running or a.starting)]
            if POLICY.max_listeners and len(busy) >= POLICY.max_listeners:
                return "❌ All places are taken right now. Try again in a few minutes."
            same = sum(a.ip == app.ip for a in busy)
            if POLICY.max_listeners_per_ip and same >= POLICY.max_listeners_per_ip:
                return "❌ You already have other sessions listening. Stop one first."
        app.starting = True
    return None


def close_session(slug: str):
    with SESSION_LOCK:
        app = SESSION_APPS.pop(slug, None)
    if app:
        app.close()


# ── Idle session reaper (visitor sessions always; others OFF by default) ────────────────────────────────────
# Sessions are permanent: nothing in this app ever tears down a session
# automatically. is_running/is_monitoring sessions are never touched here no
# matter how long they run or how much silence there is — silence is handled
# by the VAD producing no segments, not by touching the session. This reaper
# only ever considers sessions that are STOPPED (recognition off) and, even
# then, only if you explicitly opt in via IDLE_SESSION_TIMEOUT_SECONDS — set
# to 0 (default), it's fully disabled. Set a value only if you specifically
# want stopped-and-abandoned sessions to free their in-memory app object
# after N idle seconds (their settings.json is untouched either way).
IDLE_SESSION_TIMEOUT_SECONDS = int(os.environ.get("IDLE_SESSION_TIMEOUT_SECONDS", "0"))


def _idle_reaper_loop():
    last_sweep = 0.0
    while True:
        time.sleep(60)
        now = time.time()
        stale = []
        with SESSION_LOCK:
            for slug, app in SESSION_APPS.items():
                if app.is_running or app.is_monitoring:
                    continue  # never reap an actively-listening session
                limit = POLICY.idle_minutes * 60 if app.visitor else IDLE_SESSION_TIMEOUT_SECONDS
                if limit > 0 and now - app.last_active > limit:
                    stale.append((slug, app.visitor))
        for slug, visitor in stale:
            if not visitor:
                print(f"[IDLE REAPER] Closing '{slug}': stopped and unused")
            close_session(slug)
        if POLICY.public and now - last_sweep > 86400:
            last_sweep = now
            with SESSION_LOCK:
                loaded = set(SESSION_APPS)
            forget_old_visitors(POLICY.keep_days, keep=loaded)


threading.Thread(target=_idle_reaper_loop, daemon=True).start()


# ── Audio watchdog ────────────────────────────────────────────────────────────
# Stops any running session whose audio source has disappeared (unplugged
# device, disconnected browser mic, closed tab). Per-session opt-out via the
# "Auto-stop when audio is lost" setting (0 = never). See
# VoiceTranslatorApp.check_audio_watchdog.
def _audio_watchdog_loop():
    while True:
        time.sleep(1.0)
        with SESSION_LOCK:
            apps = list(SESSION_APPS.values())
        for app in apps:
            try:
                app.check_audio_watchdog()
            except Exception as exc:
                print(f"[WATCHDOG] {app.slug}: {exc}")


threading.Thread(target=_audio_watchdog_loop, daemon=True).start()


def find_app_by_popout_id(popout_id: str) -> "VoiceTranslatorApp | None":
    """
    The session that owns `popout_id`: a loaded one, or — straight after a
    server restart, before anyone reopened its UI — a saved one, which gets
    loaded. That's what lets an OBS browser source pointed at /popout/<id>
    keep working across restarts.
    """
    with SESSION_LOCK:
        for app in SESSION_APPS.values():
            if app.popout_id == popout_id:
                return app
    slug = find_slug_by_popout_id(popout_id)
    if slug:
        app = get_or_create_app(slug)
        if app.popout_id == popout_id:
            return app
    return None


def popout_id_in_use(popout_id: str, except_slug: str) -> bool:
    with SESSION_LOCK:
        for slug, app in SESSION_APPS.items():
            if slug != except_slug and app.popout_id == popout_id:
                return True
    owner = find_slug_by_popout_id(popout_id)
    return owner is not None and owner != except_slug
