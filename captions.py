"""
How captions look: from the settings to CSS. The page and the popout for OBS use
the same CSS and the same script (static/captions.js), so what you see on the
page is what your stream shows.
"""

import functools
import hashlib
import re
from pathlib import Path

FONTS_DIR = Path("fonts")
_FONT_TYPES = (".ttf", ".otf", ".woff", ".woff2")
_ACROSS = {"left": "flex-start", "center": "center", "right": "flex-end"}
_DOWN = {"top": "flex-start", "middle": "center", "bottom": "flex-end"}

# Everything the look depends on. The CSS is made from these and nothing else.
LOOK_KEYS = (
    "font_family", "custom_font", "recognized_font_size", "translated_font_size",
    "recognized_color", "translated_color", "background_color", "background_mode",
    "background_opacity", "text_alignment", "vertical_alignment", "translation_position",
    "outline_width", "outline_color", "translated_outline_width", "translated_outline_color",
    "discord_avatar_side", "discord_show_names",
)


def fonts() -> list[str]:
    """The font files somebody put in fonts/."""
    FONTS_DIR.mkdir(exist_ok=True)
    return sorted(f.name for f in FONTS_DIR.iterdir() if f.suffix.lower() in _FONT_TYPES)


class Look:
    """`css`, the background of the whole area, and a `key` that changes when they do."""

    def __init__(self, css: str, area: str):
        self.css = css
        self.area = area
        self.key = hashlib.md5(f"{area}{css}".encode(), usedforsecurity=False).hexdigest()[:12]


def look_of(settings: dict) -> Look:
    return _look(tuple(settings[k] for k in LOOK_KEYS))


@functools.lru_cache(maxsize=128)
def _look(values: tuple) -> Look:
    s = dict(zip(LOOK_KEYS, values))
    background = _background(s["background_color"], s["background_opacity"])
    boxed = s["background_mode"] == "text"  # only behind the text
    family, face = s["font_family"], ""
    if s["custom_font"]:
        name = Path(s["custom_font"]).stem.replace(" ", "_")
        family = f"'{name}', {family}"
        face = f"@font-face{{font-family:'{name}';src:url('/fonts/{s['custom_font']}')}}"
    size, small = s["recognized_font_size"], s["translated_font_size"]
    picture = max(24, int(size * 1.4))
    outline = _outline(s["outline_width"], s["outline_color"])
    small_outline = _outline(s["translated_outline_width"], s["translated_outline_color"])
    row = "row-reverse" if s["discord_avatar_side"] == "right" else "row"
    css = (
        f"{face}"
        f".vt-captions{{box-sizing:border-box;width:100%;min-height:100%;padding:20px;display:flex;"
        f"flex-direction:column;justify-content:{_DOWN[s['vertical_alignment']]};"
        f"align-items:{_ACROSS[s['text_alignment']]};text-align:{s['text_alignment']};"
        f"font-family:{family};white-space:pre-wrap;overflow-wrap:anywhere}}"
        f".vt-row{{box-sizing:border-box;max-width:100%;display:flex;flex-direction:{row};"
        f"align-items:center;gap:14px;transition:opacity .5s}}"
        + (f".vt-row{{background:{background};padding:8px 16px;border-radius:10px}}" if boxed else "")
        + f".vt-row.person{{margin:8px 0}}.vt-row.fade{{opacity:0}}"
        f".vt-text{{min-width:0;display:flex;flex-direction:column}}"
        f".vt-text>:empty{{display:none}}"
        f".rec,.tra{{margin:{'4px' if boxed else '10px'} 0}}.person .vt-text>*{{margin:2px 0}}"
        f".rec{{font-size:{size}px;color:{s['recognized_color']};{outline}}}"
        f".tra{{font-size:{small}px;color:{s['translated_color']};{small_outline}"
        f"{'order:-1' if s['translation_position'] == 'before' else ''}}}"
        f".who{{order:-2;font-size:{max(10, int(small * .8))}px;color:{s['translated_color']};"
        f"opacity:.85;{small_outline}{'' if s['discord_show_names'] else 'display:none'}}}"
        f".picture{{width:{picture}px;height:{picture}px;border-radius:50%;flex:none;object-fit:cover;"
        f"background:#5C398E;color:#fff;display:flex;align-items:center;justify-content:center;"
        f"font:bold {picture // 2}px sans-serif}}"
    )
    return Look(css, "transparent" if boxed else background)


def _background(color: str, opacity: int) -> str:
    """#RRGGBB or #RRGGBBAA, made see-through by `opacity` percent."""
    m = re.fullmatch(r"#([0-9a-fA-F]{6})([0-9a-fA-F]{2})?", color)
    if not m:
        return color
    r, g, b = bytes.fromhex(m[1])
    alpha = opacity / 100 * (int(m[2], 16) / 255 if m[2] else 1)
    return f"rgba({r},{g},{b},{alpha:.3g})"


def _outline(width: int, color: str) -> str:
    # Shadows in every direction: a real text stroke is newer than the browser
    # inside many OBS versions.
    if not width:
        return ""
    steps = range(-width, width + 1)
    return "text-shadow:" + ",".join(f"{x}px {y}px 0 {color}" for x in steps for y in steps if x or y) + ";"


POPOUT_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Captions</title>
<style>html,body{margin:0;width:100vw;height:100vh;overflow:hidden}</style>
<style id="look"></style>
<script type="module" src="/static/popout.js"></script>
</head>
<body><div id="captions" class="vt-captions"></div></body>
</html>
"""
