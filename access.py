"""
Who may do what. The site is open to everyone, unless VT_HOME says otherwise.

There is no login. Two kinds of people use the site:

- Visitors: anyone. Each gets a private session, which only opens in the
  browser that made it (a random id in a cookie; knowing its name isn't enough).
- The owner: whoever typed VT_OWNER_KEY once in this browser. Only the owner
  can open every session (like `main`), use the server's own
  sound card, or see the list of sessions.

Visitors share the owner's speech and translation servers without being told
their addresses or keys, and within the limits below.

For one person or a home network there is VT_HOME=true: everyone is the owner.
It has to be asked for, so a forgotten setting never opens the owner's side. It
does nothing when there is an owner key.
"""

import hashlib
import hmac
import ipaddress
import os
import socket
import threading
import time
from collections import OrderedDict

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

OWNER_COOKIE = "vt_owner"
OWNER_COOKIE_DAYS = 365
VISITOR_COOKIE = "vt_visitor"


def _env_bool(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, "").strip() or default))
    except ValueError:
        return default


class Policy:
    """The rules, read from the environment once at start."""

    def __init__(self):
        self.owner_key = os.environ.get("VT_OWNER_KEY", "").strip()
        self.public = bool(self.owner_key) or not _env_bool("VT_HOME")
        # Names of this site itself. Seen from here, its own public address can
        # count as "at home" and open doors that are shut to the outside.
        self.own_hosts = [h.strip() for h in os.environ.get("VT_OWN_HOSTS", "").split(",") if h.strip()]
        # Visitor sessions listening at once, in total and from one address.
        self.max_listeners = _env_int("VT_MAX_LISTENERS", 4)
        self.max_listeners_per_ip = _env_int("VT_MAX_LISTENERS_PER_IP", 2)
        # A visitor's session stops after this long; Start begins a new turn.
        self.max_minutes = _env_int("VT_MAX_MINUTES", 60)
        # Visitor requests to one of this site's servers at the same time.
        self.server_slots = max(1, _env_int("VT_SERVER_SLOTS", 2))
        # Largest Vosk model a visitor may load. Big ones take several GB of RAM.
        self.max_model_mb = _env_int("VT_MAX_MODEL_MB", 500)
        # Visitor sessions kept in memory, and how long an unused one stays.
        self.max_sessions = _env_int("VT_MAX_SESSIONS", 200)
        self.idle_minutes = max(1, _env_int("VT_VISITOR_IDLE_MINUTES", 30))
        # Saved settings of a visitor who doesn't come back.
        self.keep_days = max(1, _env_int("VT_VISITOR_KEEP_DAYS", 30))

    # ── owner ────────────────────────────────────────────────────────────────
    def owner_token(self) -> str:
        """What the owner's browser keeps: proof of the key, not the key."""
        return hmac.new(self.owner_key.encode(), b"voice-translator owner", hashlib.sha256).hexdigest()

    def key_is_right(self, key: str) -> bool:
        return bool(self.owner_key) and hmac.compare_digest(key.encode(), self.owner_key.encode())

    def is_owner(self, cookies) -> bool:
        if not self.public:
            return True
        given = cookies.get(OWNER_COOKIE) or ""
        return bool(self.owner_key) and hmac.compare_digest(given.encode(), self.owner_token().encode())


def visitor_id(cookies) -> str:
    """Which visitor this is: a hash of the id in their browser, "" without one."""
    given = cookies.get(VISITOR_COOKIE) or ""
    return hashlib.sha256(given.encode()).hexdigest() if len(given) >= 32 else ""


def client_ip(connection) -> str:
    """
    The visitor's address. The reverse proxy adds it to the end of
    X-Forwarded-For, and is only believed when it is on a private network;
    anything a visitor puts in that header themselves comes earlier in it.
    """
    peer = connection.client.host if connection.client else ""
    try:
        behind_proxy = not ipaddress.ip_address(peer).is_global
    except ValueError:
        behind_proxy = False
    if behind_proxy:
        last = (connection.headers.get("x-forwarded-for") or "").split(",")[-1].strip()
        try:
            ip = ipaddress.ip_address(last)
        except ValueError:
            return peer
        if ip.version == 6:  # one home usually has a whole /64
            return str(ipaddress.ip_network(f"{ip}/64", strict=False).network_address)
        return str(ip)
    return peer


class Rate:
    """At most `burst` calls at once per caller, refilled at `per_minute`."""

    def __init__(self, per_minute: float, burst: int, remember: int = 5000):
        self.per_second = per_minute / 60
        self.burst = burst
        self._remember = remember
        self._seen: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._lock = threading.Lock()

    def ok(self, who: str, cost: float = 1.0) -> bool:
        now = time.monotonic()
        with self._lock:
            left, then = self._seen.pop(who, (float(self.burst), now))
            left = min(float(self.burst), left + (now - then) * self.per_second)
            allowed = left >= cost
            self._seen[who] = (left - cost if allowed else left, now)
            while len(self._seen) > self._remember:
                self._seen.popitem(last=False)
            return allowed


# ── A visitor's own servers ───────────────────────────────────────────────────
# Visitors may use their own Whisper or AI server, so this server calls an
# address they typed. That must never reach the home network. The check is on
# the connection itself, after the name was looked up and before anything is
# sent, so a name that changes its answer or a redirect can't get around it.
class NotPublicAddress(requests.exceptions.ConnectionError):
    def __init__(self):
        super().__init__("this address is not on the public internet")


_own_hosts: list[str] = []
_own_addresses: tuple[float, set[str]] = (float("-inf"), set())


def protect_own_hosts(names: list[str]) -> None:
    """Treat the addresses of these names like private ones."""
    global _own_hosts, _own_addresses
    _own_hosts = names
    _own_addresses = (float("-inf"), set())


def _is_own(address: str) -> bool:
    global _own_addresses
    looked_up, known = _own_addresses
    if _own_hosts and time.monotonic() - looked_up > 300:  # a home address can change
        found = set()
        for name in _own_hosts:
            try:
                found |= {info[4][0] for info in socket.getaddrinfo(name, None)}
            except OSError:
                found |= known
        known = found
        _own_addresses = (time.monotonic(), known)
    return address in known


def _checked(sock):
    address = ipaddress.ip_address(sock.getpeername()[0].split("%")[0])
    address = getattr(address, "ipv4_mapped", None) or address
    if not address.is_global or _is_own(str(address)):
        sock.close()
        raise NotPublicAddress
    return sock


class _PublicHTTP(HTTPConnection):
    def _new_conn(self):
        return _checked(super()._new_conn())


class _PublicHTTPS(HTTPSConnection):
    def _new_conn(self):
        return _checked(super()._new_conn())


class _PublicHTTPPool(HTTPConnectionPool):
    ConnectionCls = _PublicHTTP


class _PublicHTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _PublicHTTPS


class _PublicOnly(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {"http": _PublicHTTPPool, "https": _PublicHTTPSPool}


def public_only_session() -> requests.Session:
    """A requests session that can't reach private or local addresses."""
    session = requests.Session()
    session.trust_env = False  # a proxy from the environment would hide the real address
    session.mount("http://", _PublicOnly())
    session.mount("https://", _PublicOnly())
    return session
