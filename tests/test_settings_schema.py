"""Tests for settings_schema.py: what a page may set, and what it is shown."""

import json

import pytest

from settings_schema import (
    DEFAULTS,
    FIELDS,
    KEY_OF_ADDRESS,
    OWNER_KEYS,
    SECRET_KEYS,
    SERVICES,
    clean,
    describe,
)


def test_every_default_is_a_value_the_setting_accepts():
    good, bad = clean(DEFAULTS)
    assert bad == {}
    assert good == DEFAULTS


def test_unknown_settings_are_dropped():
    good, _ = clean({"popout_id": "x", "visitor": False, "nonsense": 1})
    assert good == {}


@pytest.mark.parametrize("key, value", [
    ("recognition_engine", "rm -rf"),
    ("recognized_color", "red;}</style><script>"),
    ("font_family", "Arial'; } body { display:none"),
    ("custom_font", "../../etc/passwd"),
    ("whisper_host", "file:///etc/passwd"),
    ("whisper_host", "javascript:alert(1)"),
    ("enable_translation", "yes"),
    ("vad_threshold", "loud"),
    ("vad_threshold", float("nan")),
    ("whisper_api_key", "x" * 5000),
    ("whisper_api_key", "abc\r\nX-Other: header"),
])
def test_bad_values_are_refused(key, value):
    good, bad = clean({key: value})
    assert key not in good
    assert key in bad


def test_numbers_are_kept_in_range():
    good, _ = clean({"recognized_font_size": 9999, "background_opacity": -5})
    assert good == {"recognized_font_size": 120, "background_opacity": 0}


def test_colours_are_made_the_same():
    good, _ = clean({"recognized_color": "#abc", "translated_color": "rgba(255, 0, 0, 1)"})
    assert good == {"recognized_color": "#AABBCC", "translated_color": "#FF0000"}


def test_visitors_are_not_offered_what_is_the_owners():
    keys = {f["key"] for f in describe(False, set())["fields"]}
    assert not keys & set(OWNER_KEYS)
    text = json.dumps(describe(False, set()))
    assert "hardware" not in text


def test_the_sites_server_is_only_offered_when_there_is_one():
    without = {f["key"] for f in describe(False, set())["fields"]}
    with_it = {f["key"] for f in describe(False, {"whisper"})["fields"]}
    assert "whisper_server" not in without
    assert "whisper_server" in with_it


def test_every_server_key_is_tied_to_its_address():
    # Without this, pointing a session at another server would send it the key.
    keys = {f["key"] for f in FIELDS if f["key"].endswith("_api_key")}
    assert keys == set(KEY_OF_ADDRESS.values())
    assert keys <= set(SECRET_KEYS)
    assert keys <= {k for ks in SERVICES.values() for k in ks}
