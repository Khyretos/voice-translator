"""
Every setting in one place: what it is, what it may be, and where it shows.

- The page draws its settings panel from `describe()`, so a new setting needs
  one line here and nothing in the page.
- `clean()` is the only way a value from outside gets into a session. Captions
  are put into HTML and CSS with these values, so nothing is stored unchecked.
"""

import os
import re

# Panel sections, in order.
SECTIONS = [
    ("speech", "Speech"),
    ("sound", "Sound"),
    ("translation", "Translation"),
    ("look", "Captions"),
]

SYSTEM_FONTS = [
    "Arial",
    "Helvetica",
    "Courier New",
    "Georgia",
    "Verdana",
    "Times New Roman",
    "Comic Sans MS",
    "Impact",
]

FIELDS: list[dict] = []


def _f(key, section, type_, label, default, **extra):
    FIELDS.append(
        {
            "key": key,
            "section": section,
            "type": type_,
            "label": label,
            "default": default,
            **extra,
        }
    )


def _range(key, section, label, default, lo, hi, step, **extra):
    _f(key, section, "range", label, default, min=lo, max=hi, step=step, **extra)


def _whisper_fields(prefix, section, when, own, group, endpoint):
    """The connection + decoding settings Whisper needs, for speech and for translation."""
    base = {"when": {**when, own: ["own"]}}
    _f(
        f"{prefix}_host",
        section,
        "url",
        "Server address",
        "http://localhost:9000",
        **base,
    )
    _f(
        f"{prefix}_api_key",
        section,
        "secret",
        "Key",
        "",
        help="Only if your server asks for one.",
        **base,
    )
    _f(f"{prefix}_model", section, "text", "Model", "whisper-large-v3", **base)
    adv = {**base, "group": group}
    _range(f"{prefix}_temperature", section, "Temperature", 0.0, 0, 1, 0.1, **adv)
    _range(f"{prefix}_best_of", section, "Best of", 5, 1, 10, 1, int=True, **adv)
    _range(f"{prefix}_beam_size", section, "Beam size", 5, 1, 10, 1, int=True, **adv)
    _range(f"{prefix}_patience", section, "Patience", 1.0, 0, 2, 0.1, **adv)
    _range(f"{prefix}_length_penalty", section, "Length penalty", 1.0, 0, 2, 0.1, **adv)
    _f(f"{prefix}_suppress_tokens", section, "text", "Suppress tokens", "-1", **adv)
    _f(
        f"{prefix}_initial_prompt",
        section,
        "text",
        "Starting prompt",
        "",
        help="Names and words it should know.",
        **adv,
    )
    _f(
        f"{prefix}_condition_on_previous_text",
        section,
        "bool",
        "Use the previous sentence",
        False,
        help="Can make it repeat itself. Best left off.",
        **adv,
    )
    _range(
        f"{prefix}_temperature_increment_on_fallback",
        section,
        "Temperature step on retry",
        0.2,
        0,
        1,
        0.1,
        **adv,
    )
    _range(
        f"{prefix}_no_speech_threshold",
        section,
        "No-speech limit",
        0.6,
        0,
        1,
        0.1,
        **adv,
    )
    _range(
        f"{prefix}_logprob_threshold",
        section,
        "Confidence limit",
        -1.0,
        -5,
        0,
        0.1,
        **adv,
    )
    _range(
        f"{prefix}_compression_ratio_threshold",
        section,
        "Repetition limit",
        2.4,
        0,
        5,
        0.1,
        **adv,
    )
    _f(
        f"{prefix}_endpoint_url",
        section,
        "url",
        "Full address",
        "",
        help=f"Used as it is, instead of server address + {endpoint}.",
        **adv,
    )
    _f(
        f"{prefix}_response_text_path",
        section,
        "text",
        "Where the text is in the answer",
        "",
        help="For example result.text. Skips the limits above.",
        **adv,
    )


# ── Speech ────────────────────────────────────────────────────────────────────
_f(
    "recognition_engine",
    "speech",
    "cards",
    "Speech engine",
    "vosk",
    options=[
        ["vosk", "Vosk", "Fast, runs here, one language per model"],
        ["whisper", "Whisper", "Most accurate, needs a Whisper server"],
        ["moonshine", "Moonshine", "Light, runs here, 8 languages"],
    ],
)
_VOSK = {"when": {"recognition_engine": ["vosk"]}}
_f("vosk_model", "speech", "choice", "Vosk model", "", source="vosk_models", **_VOSK)
_f(
    "display_interim",
    "speech",
    "bool",
    "Show words while you speak",
    True,
    when={"recognition_engine": ["vosk", "moonshine"]},
)
_WH = {"recognition_engine": ["whisper"]}
_f(
    "whisper_server",
    "speech",
    "seg",
    "Whisper server",
    "own",
    options=[["site", "This site's"], ["own", "My own"]],
    service="whisper",
    when=_WH,
)
_f(
    "whisper_language",
    "speech",
    "text",
    "Language code",
    "en",
    max_length=16,
    when=_WH,
    help="Set by “Spoken language”. Empty lets Whisper guess.",
)
_f("whisper_interim", "speech", "bool", "Show words while you speak", True, when=_WH)
_range(
    "whisper_max_segment_s",
    "speech",
    "Longest piece (seconds)",
    6.0,
    2,
    30,
    1,
    when=_WH,
    help="Lower is quicker, higher understands more.",
)
_f(
    "whisper_low_latency",
    "speech",
    "bool",
    "Fast decoding",
    True,
    when={**_WH, "whisper_server": ["own"]},
    help="Quicker captions, slightly less accurate.",
)
_whisper_fields(
    "whisper", "speech", _WH, "whisper_server", "Fine-tuning", "/audio/transcriptions"
)
_MOON = {"when": {"recognition_engine": ["moonshine"]}}
_f(
    "moonshine_language",
    "speech",
    "choice",
    "Language",
    "en",
    source="moonshine_languages",
    help="The model downloads the first time.",
    **_MOON,
)
_f(
    "moonshine_cache_dir",
    "speech",
    "path",
    "Model folder",
    "moonshine_models",
    owner=True,
    **_MOON,
)

# ── Sound ─────────────────────────────────────────────────────────────────────
_f(
    "audio_mode",
    "sound",
    "cards",
    "Listen to",
    "hardware",
    options=[
        ["browser_mic", "My microphone", "This device"],
        ["browser_display", "Tab or screen", "Share it with its sound"],
        ["discord", "Discord call", "Captions for each person"],
        ["hardware", "Server sound card", "A device plugged into the server"],
    ],
)
_f(
    "microphone",
    "sound",
    "choice",
    "Input device",
    0,
    source="microphones",
    owner=True,
    when={"audio_mode": ["hardware"]},
)
_DC = {"when": {"audio_mode": ["discord"]}}
_f(
    "discord_bot_token",
    "sound",
    "secret",
    "Bot token",
    "",
    help="How to make a bot: see DISCORD.md.",
    **_DC,
)
_f(
    "discord_user_id",
    "sound",
    "text",
    "Your Discord user ID",
    "",
    max_length=32,
    help="The bot follows you between voice channels.",
    **_DC,
)
_f(
    "discord_ignore_ids",
    "sound",
    "text",
    "Leave out these user IDs",
    "",
    max_length=2000,
    help="Separate with commas.",
    **_DC,
)
_f(
    "discord_avatar_side",
    "sound",
    "seg",
    "Picture side",
    "left",
    options=[["left", "Left"], ["right", "Right"]],
    **_DC,
)
_f("discord_show_names", "sound", "bool", "Show names", True, **_DC)
_range(
    "discord_max_speakers",
    "sound",
    "Most people on screen",
    4,
    1,
    10,
    1,
    int=True,
    **_DC,
)
_range(
    "vad_threshold",
    "sound",
    "Counts as speech from (dB)",
    -30.0,
    -60,
    0,
    1,
    help="Set the marker just above your background noise.",
)
_range(
    "vad_end_silence_ms",
    "sound",
    "Pause that ends a sentence (ms)",
    300,
    0,
    2000,
    50,
    int=True,
    help="Higher if sentences get cut in two.",
)
_range(
    "vad_min_speech_ms",
    "sound",
    "Ignore sounds shorter than (ms)",
    200,
    50,
    800,
    10,
    int=True,
    when=_WH,
    help="Keeps knocks and clicks out of the captions.",
)
_range(
    "noise_filter_threshold",
    "sound",
    "Noise filter",
    0.0,
    0,
    1,
    0.05,
    help="0 is off. High values can soften your voice.",
)
_range(
    "audio_watchdog_seconds",
    "sound",
    "Stop when the sound is gone (seconds)",
    8,
    0,
    60,
    1,
    int=True,
    help="0 never stops by itself.",
)

# ── Translation ───────────────────────────────────────────────────────────────
_f("enable_translation", "translation", "bool", "Translate", False)
_TR = {"enable_translation": [True]}
_f(
    "translation_mode",
    "translation",
    "cards",
    "Translate with",
    "argos",
    when=_TR,
    options=[
        ["argos", "Argos", "Runs here, installed languages only"],
        ["ai", "AI model", "Best sentences, any language"],
        ["libretranslate", "LibreTranslate", "Needs a LibreTranslate server"],
        ["whisper", "Whisper", "Straight from the sound, to English only"],
    ],
)
_LANG = {**_TR, "translation_mode": ["ai", "libretranslate"]}
_f(
    "source_language",
    "translation",
    "text",
    "From (code)",
    "en",
    max_length=32,
    when=_LANG,
    group="Language codes",
)
_f(
    "target_language",
    "translation",
    "text",
    "To (code)",
    "es",
    max_length=32,
    when=_LANG,
    group="Language codes",
)
_AR = {**_TR, "translation_mode": ["argos"]}
_f(
    "argos_source_lang",
    "translation",
    "text",
    "From (code)",
    "en",
    max_length=16,
    when=_AR,
    group="Language codes",
)
_f(
    "argos_target_lang",
    "translation",
    "text",
    "To (code)",
    "es",
    max_length=16,
    when=_AR,
    group="Language codes",
)
_AI = {**_TR, "translation_mode": ["ai"]}
_f(
    "ai_server",
    "translation",
    "seg",
    "AI server",
    "own",
    options=[["site", "This site's"], ["own", "My own"]],
    service="ai",
    when=_AI,
)
_AIO = {**_AI, "ai_server": ["own"]}
_f(
    "ai_host",
    "translation",
    "url",
    "Server address",
    "http://localhost:11434",
    when=_AIO,
    help="Without /v1/chat/completions, that is added.",
)
_f(
    "ai_api_key",
    "translation",
    "secret",
    "Key",
    "",
    when=_AIO,
    help="Empty for Ollama.",
)
_f("ai_model", "translation", "text", "Model", "", when=_AIO, placeholder="llama3.2")
_AIG = {"when": _AIO, "group": "Custom prompt and request"}
_f(
    "ai_translation_prompt_template",
    "translation",
    "area",
    "Prompt",
    "",
    max_length=4000,
    help="Uses {source_lang}, {target_lang} and {text}.",
    placeholder_from="prompt",
    **_AIG,
)
_f(
    "ai_endpoint_url",
    "translation",
    "url",
    "Full address",
    "",
    help="Used as it is.",
    **_AIG,
)
_f(
    "ai_request_body_template",
    "translation",
    "area",
    "Request (JSON)",
    "",
    max_length=8000,
    placeholder_from="body",
    **_AIG,
)
_f(
    "ai_response_text_path",
    "translation",
    "text",
    "Where the text is in the answer",
    "",
    placeholder_from="path",
    **_AIG,
)
_LT = {**_TR, "translation_mode": ["libretranslate"]}
_f(
    "libretranslate_server",
    "translation",
    "seg",
    "LibreTranslate server",
    "own",
    options=[["site", "This site's"], ["own", "My own"]],
    service="libretranslate",
    when=_LT,
)
_LTO = {**_LT, "libretranslate_server": ["own"]}
_f(
    "libretranslate_host",
    "translation",
    "url",
    "Server address",
    "",
    when=_LTO,
    placeholder="http://localhost:5000",
)
_f("libretranslate_api_key", "translation", "secret", "Key", "", when=_LTO)
_WT = {**_TR, "translation_mode": ["whisper"]}
_f(
    "whisper_translate_server",
    "translation",
    "seg",
    "Whisper server",
    "own",
    options=[["site", "This site's"], ["own", "My own"]],
    service="whisper_translate",
    when=_WT,
)
_whisper_fields(
    "whisper_translate",
    "translation",
    _WT,
    "whisper_translate_server",
    "Fine-tuning",
    "/audio/translations",
)

# ── Caption look ──────────────────────────────────────────────────────────────
_f("font_family", "look", "choice", "Font", "Arial", source="fonts")
_f("custom_font", "look", "hidden", "Own font file", "")
_range("recognized_font_size", "look", "Text size", 48, 12, 120, 2, int=True)
_range("translated_font_size", "look", "Translation size", 32, 12, 120, 2, int=True)
_f("recognized_color", "look", "color", "Text", "#FFFFFF", row="colours")
_f("translated_color", "look", "color", "Translation", "#CCCCCC", row="colours")
_f("background_color", "look", "color", "Background", "#000000", row="colours")
_f(
    "background_mode",
    "look",
    "seg",
    "Background covers",
    "full",
    options=[["full", "Everything"], ["text", "Only behind text"]],
)
_range(
    "background_opacity", "look", "Background strength (%)", 100, 0, 100, 5, int=True
)
_f(
    "text_alignment",
    "look",
    "seg",
    "Align",
    "center",
    options=[["left", "Left"], ["center", "Centre"], ["right", "Right"]],
)
_f(
    "vertical_alignment",
    "look",
    "seg",
    "Place",
    "middle",
    options=[["top", "Top"], ["middle", "Middle"], ["bottom", "Bottom"]],
)
_f(
    "translation_position",
    "look",
    "seg",
    "Translation goes",
    "after",
    options=[["before", "Above"], ["after", "Below"]],
)
_range("fade_timeout", "look", "Fade after (seconds)", 5.0, 0.1, 10, 0.1)
_OUT = {"group": "Outline"}
_range("outline_width", "look", "Text outline", 0, 0, 10, 1, int=True, **_OUT)
_f("outline_color", "look", "color", "Text outline colour", "#000000", **_OUT)
_range(
    "translated_outline_width",
    "look",
    "Translation outline",
    0,
    0,
    10,
    1,
    int=True,
    **_OUT,
)
_f(
    "translated_outline_color",
    "look",
    "color",
    "Translation outline colour",
    "#000000",
    **_OUT,
)
_TIME = {"group": "Reading speed"}
_f(
    "subtitle_mode",
    "look",
    "seg",
    "Show captions",
    "instant",
    options=[["instant", "At once"], ["buffered", "Paced"]],
    help="Paced keeps each piece up long enough to read.",
    **_TIME,
)
_BUF = {**_TIME, "when": {"subtitle_mode": ["buffered"]}}
_range(
    "subtitle_cps",
    "look",
    "Letters per second",
    21,
    5,
    50,
    1,
    int=True,
    help="Films use about 17.",
    **_BUF,
)
_range(
    "subtitle_max_lines", "look", "Sentences at a time", 2, 1, 4, 1, int=True, **_BUF
)


BY_KEY = {f["key"]: f for f in FIELDS}
DEFAULTS = {f["key"]: f["default"] for f in FIELDS}
SECRET_KEYS = tuple(f["key"] for f in FIELDS if f["type"] == "secret")
OWNER_KEYS = tuple(f["key"] for f in FIELDS if f.get("owner"))

# What "This site's" stands for: these keys then come from the owner's main
# session, on the server only. A page is never told their values.
SERVICES = {
    "whisper": [
        k
        for k in BY_KEY
        if k.startswith("whisper_")
        and not k.startswith("whisper_translate_")
        and k
        not in (
            "whisper_server",
            "whisper_language",
            "whisper_interim",
            "whisper_max_segment_s",
        )
    ],
    "whisper_translate": [
        k
        for k in BY_KEY
        if k.startswith("whisper_translate_") and k != "whisper_translate_server"
    ],
    "ai": [k for k in BY_KEY if k.startswith("ai_") and k != "ai_server"],
    "libretranslate": ["libretranslate_host", "libretranslate_api_key"],
}
# A saved key belongs to the server it was typed for. When one of these
# addresses changes, the key next to it is forgotten, so nobody can point a
# session at their own server and have the key sent there.
KEY_OF_ADDRESS = {
    "whisper_host": "whisper_api_key",
    "whisper_endpoint_url": "whisper_api_key",
    "whisper_translate_host": "whisper_translate_api_key",
    "whisper_translate_endpoint_url": "whisper_translate_api_key",
    "ai_host": "ai_api_key",
    "ai_endpoint_url": "ai_api_key",
    "libretranslate_host": "libretranslate_api_key",
}

# Servers can also be set in .env, so the key isn't typed into a page or saved
# with the settings: VT_AI_HOST, VT_AI_KEY, VT_AI_MODEL, and so on.
_ENV_NAMES = {
    "whisper": "VT_WHISPER",
    "ai": "VT_AI",
    "libretranslate": "VT_LIBRETRANSLATE",
}


def server_from_env(service: str) -> dict:
    """The settings for this service from the environment, {} when it has no address there."""
    name = _ENV_NAMES.get(service)
    host = os.environ.get(f"{name}_HOST", "").strip() if name else ""
    if not host:
        return {}
    found = {
        f"{service}_host": host,
        f"{service}_api_key": os.environ.get(f"{name}_KEY", "").strip(),
    }
    if f"{service}_endpoint_url" in BY_KEY:
        found[f"{service}_endpoint_url"] = (
            ""  # a full address typed earlier would win from this one
        )
    model = os.environ.get(f"{name}_MODEL", "").strip()
    if model and f"{service}_model" in BY_KEY:
        found[f"{service}_model"] = model
    body = os.environ.get(f"{name}_BODY", "").strip()
    if body and f"{service}_request_body_template" in BY_KEY:
        found[f"{service}_request_body_template"] = body
    return found


_HEX = re.compile(r"#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})")
_RGB = re.compile(
    r"rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*(?:,\s*([\d.]+)\s*)?\)"
)
_FONT_FILE = re.compile(r"[\w\- .()]{1,100}\.(ttf|otf|woff2?)", re.IGNORECASE)


def _color(value) -> str:
    """Any colour a picker can give, as #rrggbb (or #rrggbbaa)."""
    text = str(value).strip()
    m = _HEX.fullmatch(text)
    if m:
        digits = m.group(1)
        if len(digits) == 3:
            digits = "".join(c * 2 for c in digits)
        return f"#{digits.upper()}"
    m = _RGB.fullmatch(text)
    if m:
        out = "#" + "".join(
            f"{max(0, min(255, round(float(m.group(i))))):02X}" for i in (1, 2, 3)
        )
        if m.group(4) is not None and float(m.group(4)) < 1:
            out += f"{round(max(0.0, float(m.group(4))) * 255):02X}"
        return out
    raise ValueError("not a colour")


def _bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value in (0, 1):
        return bool(value)
    raise ValueError("not on or off")


def clean_value(key: str, value):
    """`value` in the form this setting needs. Raises ValueError when it can't be."""
    f = BY_KEY[key]
    kind = f["type"]
    if kind == "bool":
        return _bool(value)
    if kind == "range":
        if isinstance(value, bool):
            raise ValueError("not a number")
        number = float(value)
        if number != number:  # NaN
            raise ValueError("not a number")
        number = max(float(f["min"]), min(float(f["max"]), number))
        return round(number) if f.get("int") else round(number, 3)
    if kind == "color":
        return _color(value)
    if kind in ("seg", "cards"):
        if value not in [o[0] for o in f["options"]]:
            raise ValueError("not one of the choices")
        return value
    if key == "microphone":
        return int(value)
    text = "" if value is None else str(value)
    if len(text) > f.get("max_length", 500):
        raise ValueError("too long")
    if kind != "area":
        text = text.strip()
        if any(ord(c) < 32 for c in text):
            raise ValueError("has characters that can't be used")
    if kind == "url" and text and not re.match(r"https?://[^\s/]", text):
        raise ValueError("should start with http:// or https://")
    if key == "font_family" and text not in SYSTEM_FONTS:
        raise ValueError("not a known font")
    if key == "custom_font" and text and not _FONT_FILE.fullmatch(text):
        raise ValueError("not a font file")
    return text


def clean(data: dict) -> tuple[dict, dict]:
    """Split `data` into (usable values, {key: why not}). Unknown keys are left out."""
    good, bad = {}, {}
    for key, value in data.items():
        if key not in BY_KEY:
            continue
        try:
            good[key] = clean_value(key, value)
        except (TypeError, ValueError, OverflowError) as exc:
            bad[key] = str(exc)
    return good, bad


def describe(owner: bool, services: set[str]) -> dict:
    """The settings panel, for the page. `services` are the ones this site offers."""
    fields = []
    for f in FIELDS:
        if f.get("owner") and not owner:
            continue
        if f.get("service") and f["service"] not in services:
            continue
        shown = {
            k: v
            for k, v in f.items()
            if k not in ("owner", "service", "int", "max_length")
        }
        if f["key"] == "audio_mode" and not owner:
            shown["options"] = [o for o in f["options"] if o[0] != "hardware"]
            shown["default"] = "browser_mic"
        fields.append(shown)
    return {"sections": [list(s) for s in SECTIONS], "fields": fields}
