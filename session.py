"""
Session names ("slugs").

A session is a name, like `khyretos` in https://host/?session=khyretos or
https://host/khyretos. One name is one VoiceTranslatorApp and one settings
file, so opening the same address again, in a new tab or after a reload, gets
the same session. The page sends the name with every request. See SESSIONS.md.
"""

import re

from starlette.middleware.base import BaseHTTPMiddleware

# The slug a request gets when it names no session explicitly. Fixed and
# human-readable rather than a random token, so "just open the site"
# reliably means "my one main session".
DEFAULT_SLUG = "main"

# First parts of a path that are the app's own, or something browsers ask for.
# Anything else, as in /khyretos, is a session name.
RESERVED_PATH_SEGMENTS = {
    "",
    "api",
    "static",
    "ws",
    "popout",
    "popout_data",
    "fonts",
    "favicon.ico",
    "robots.txt",
    "manifest.json",
}


def sanitize_slug(raw: str) -> str:
    """Keep a slug URL/filename-safe: alphanumerics, dash, underscore only."""
    return re.sub(r"[^a-zA-Z0-9_-]", "", raw or "")[:64]


class SessionSlugMiddleware(BaseHTTPMiddleware):
    """
    Opened as /<name>: go to /?session=<name>, where the page looks for it.
    Behind nginx with the rewrite from SESSIONS.md this doesn't come up.
    """

    async def dispatch(self, request, call_next):
        if not request.query_params.get("session"):
            seg = request.url.path.strip("/").split("/")[0]
            if seg and seg not in RESERVED_PATH_SEGMENTS:
                clean = sanitize_slug(seg)
                if clean:
                    from starlette.responses import RedirectResponse

                    return RedirectResponse(url=f"/?session={clean}", status_code=307)
        return await call_next(request)
