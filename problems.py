"""What went wrong with a speech or translation server, in words for the page."""

import requests


class NotTranslated(Exception):
    """A translation that can't be made. The text is for the page."""


def explain(server: str, failure) -> str:
    """`failure`: an HTTP status code, or what `requests` raised."""
    if (
        isinstance(failure, requests.exceptions.HTTPError)
        and failure.response is not None
    ):
        failure = failure.response.status_code
    if isinstance(failure, int):
        if failure in (401, 403):
            return (
                f"The {server} server refuses the key. Check the address and the key."
            )
        if failure in (400, 404, 405, 422):
            return f"The {server} server doesn't know this address or model."
        if failure == 429:
            return f"The {server} server is too busy."
        return f"The {server} server answered with an error ({failure})."
    if isinstance(failure, requests.exceptions.Timeout):
        return f"The {server} server is too slow to answer."
    if isinstance(failure, requests.exceptions.ConnectionError):
        return f"Can't reach the {server} server. Check that it's on and that its address is right."
    return f"The {server} server gave an answer that makes no sense here."


def look_up(data, path: str):
    """
    Follow a path like "choices.0.message.content" through an answer. Raises
    KeyError, IndexError, TypeError or ValueError when it isn't there.
    """
    for step in path.split("."):
        data = data[int(step)] if isinstance(data, list) else data[step]
    return data
