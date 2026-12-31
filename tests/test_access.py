"""Tests for access.py: owner and visitors, addresses, limits."""

import http.server
import threading
import types

import access
import pytest
import requests
from access import NotPublicAddress, Policy, Rate, client_ip, public_only_session


@pytest.fixture
def public(monkeypatch):
    monkeypatch.delenv("VT_HOME", raising=False)
    monkeypatch.setenv("VT_OWNER_KEY", "correct horse")
    return Policy()


class TestOwner:
    @pytest.mark.parametrize("home", [None, "", "false", "0", "ture"])
    def test_with_nothing_set_nobody_is_the_owner(self, monkeypatch, home):
        monkeypatch.delenv("VT_OWNER_KEY", raising=False)
        (
            monkeypatch.setenv("VT_HOME", home)
            if home is not None
            else monkeypatch.delenv("VT_HOME", raising=False)
        )
        assert Policy().public
        assert not Policy().is_owner({})

    def test_everybody_is_the_owner_at_home(self, monkeypatch):
        monkeypatch.delenv("VT_OWNER_KEY", raising=False)
        monkeypatch.setenv("VT_HOME", "true")
        assert Policy().is_owner({})

    def test_an_owner_key_wins_from_home(self, monkeypatch, public):
        monkeypatch.setenv("VT_HOME", "true")
        assert not Policy().is_owner({})

    def test_a_visitor_is_not(self, public):
        assert not public.is_owner({})
        assert not public.is_owner(
            {"vt_owner": "correct horse"}
        )  # the key isn't the cookie

    def test_the_key_opens_it(self, public):
        assert public.key_is_right("correct horse")
        assert public.is_owner({"vt_owner": public.owner_token()})

    def test_no_key_set_means_no_owner(self, monkeypatch):
        monkeypatch.delenv("VT_HOME", raising=False)
        monkeypatch.delenv("VT_OWNER_KEY", raising=False)
        p = Policy()
        assert not p.key_is_right("")
        assert not p.is_owner({"vt_owner": p.owner_token()})


def _conn(peer, forwarded=None):
    return types.SimpleNamespace(
        client=types.SimpleNamespace(host=peer),
        headers={"x-forwarded-for": forwarded} if forwarded else {},
    )


class TestClientIp:
    def test_behind_the_proxy(self):
        assert client_ip(_conn("127.0.0.1", "8.8.8.8")) == "8.8.8.8"

    def test_a_made_up_header_does_not_help(self):
        assert client_ip(_conn("127.0.0.1", "1.1.1.1, 8.8.8.8")) == "8.8.8.8"

    def test_the_header_is_ignored_without_a_proxy(self):
        assert client_ip(_conn("8.8.8.8", "1.1.1.1")) == "8.8.8.8"

    def test_one_home_is_one_ipv6_caller(self):
        a = client_ip(_conn("127.0.0.1", "2a02:a210:1:2::1"))
        assert a == client_ip(_conn("127.0.0.1", "2a02:a210:1:2:ffff::9"))


def test_rate_refills(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(access.time, "monotonic", lambda: now[0])
    rate = Rate(per_minute=60, burst=2)
    assert [rate.ok("a") for _ in range(3)] == [True, True, False]
    assert rate.ok("b")
    now[0] = 1.0
    assert rate.ok("a")
    assert not rate.ok("a")


class TestPublicOnly:
    @pytest.fixture
    def server(self):
        hits = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                hits.append(self.path)
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        yield srv.server_address[1], hits
        srv.shutdown()

    @pytest.mark.parametrize(
        "host", ["127.0.0.1", "localhost", "[::ffff:127.0.0.1]", "2130706433"]
    )
    def test_home_is_out_of_reach(self, server, host):
        port, hits = server
        with pytest.raises(requests.exceptions.ConnectionError):
            public_only_session().get(f"http://{host}:{port}/", timeout=3)
        assert hits == []

    def test_an_address_on_the_internet_is_fine(self):
        assert access._checked(_Sock("8.8.8.8"))

    @pytest.mark.parametrize(
        "ip",
        [
            "10.0.0.1",
            "172.17.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "::1",
            "fe80::1%eth0",
            "fd00::1",
        ],
    )
    def test_private_addresses_are_refused(self, ip):
        sock = _Sock(ip)
        with pytest.raises(NotPublicAddress):
            access._checked(sock)
        assert sock.closed

    def test_the_sites_own_public_address_is_refused(self, monkeypatch):
        monkeypatch.setattr(
            access.socket,
            "getaddrinfo",
            lambda name, port: [(0, 0, 0, "", ("9.9.9.9", 0))],
        )
        access.protect_own_hosts(["voice.example.com"])
        try:
            with pytest.raises(NotPublicAddress):
                access._checked(_Sock("9.9.9.9"))
            assert access._checked(_Sock("8.8.8.8"))
        finally:
            access.protect_own_hosts([])


class _Sock:
    def __init__(self, ip):
        self.ip = ip
        self.closed = False

    def getpeername(self):
        return (self.ip, 80)

    def close(self):
        self.closed = True
