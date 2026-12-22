"""Tests for session.py: session names, and addresses like /khyretos."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from session import (
    DEFAULT_SLUG,
    RESERVED_PATH_SEGMENTS,
    SessionSlugMiddleware,
    sanitize_slug,
)


class TestSanitizeSlug:
    def test_strips_unsafe_characters(self):
        assert sanitize_slug("khyretos!@# $%") == "khyretos"

    def test_cannot_leave_the_settings_folder(self):
        assert sanitize_slug("../../etc/passwd") == "etcpasswd"

    def test_keeps_alphanumeric_dash_underscore(self):
        assert sanitize_slug("my-session_123") == "my-session_123"

    def test_truncates_to_64_chars(self):
        assert len(sanitize_slug("a" * 200)) == 64

    def test_none_or_empty_returns_empty(self):
        assert sanitize_slug("") == ""
        assert sanitize_slug(None) == ""


class TestPrettyAddress:
    def client(self):
        web = FastAPI()
        web.add_middleware(SessionSlugMiddleware)

        @web.get("/{path:path}")
        def anything(path: str):
            return {"path": path}

        return TestClient(web, follow_redirects=False)

    def test_name_in_the_path_goes_to_that_session(self):
        r = self.client().get("/khyretos")
        assert r.status_code == 307
        assert r.headers["location"] == "/?session=khyretos"

    def test_the_apps_own_paths_are_left_alone(self):
        for path in RESERVED_PATH_SEGMENTS:
            assert self.client().get(f"/{path}").status_code == 200

    def test_a_named_session_is_left_alone(self):
        assert self.client().get("/x?session=khyretos").status_code == 200

    def test_main_can_be_opened_by_name(self):
        assert DEFAULT_SLUG not in RESERVED_PATH_SEGMENTS
