"""Tests for the HTTP request layer: transient-error retry, the SSRF guard, and
the headers actually sent."""

from __future__ import annotations

import pytest
import requests

from app.adapters import http
from app.adapters.http import make_robust_request


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    # The retry layer now backs off with time.sleep; stub it so tests are fast.
    monkeypatch.setattr(http.time, "sleep", lambda *_: None)


class _FakeResponse:
    def __init__(
        self,
        status_code=200,
        headers=None,
        url="https://example.com",
        is_redirect=False,
    ):
        self.status_code = status_code
        self.headers = headers or {}
        self.url = url
        # Redirects are now followed manually and every hop is SSRF-validated,
        # so the fake must advertise whether it is a redirect (and carry a
        # Location header) to drive the redirect loop.
        self.is_redirect = is_redirect
        self.chunks = [b"body"]

    def iter_content(self, chunk_size):
        yield from self.chunks

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def raise_for_status(self):
        if self.status_code >= 400:
            err = requests.exceptions.HTTPError(f"{self.status_code}")
            err.response = self  # type: ignore[attr-defined]
            raise err


class _FakeSession:
    """Records calls and returns queued responses/exceptions in order."""

    def __init__(self, outcomes):
        self._outcomes = list(outcomes)
        self.headers = {}
        self.calls = 0
        # Headers as actually sent, per request: the session's own dict plus the
        # per-request overrides, which is what requests would put on the wire.
        self.sent_headers: list[dict] = []

    def get(self, url, **kwargs):
        self.calls += 1
        merged = dict(self.headers)
        merged.update(kwargs.get("headers") or {})
        self.sent_headers.append(merged)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _patch_session(monkeypatch, session):
    monkeypatch.setattr(http.requests, "Session", lambda: session)


class TestMakeRobustRequest:
    def test_success_first_try(self, monkeypatch):
        session = _FakeSession([_FakeResponse(200)])
        _patch_session(monkeypatch, session)
        resp = make_robust_request("https://example.com")
        assert resp is not None
        assert session.calls == 1

    def test_retries_transient_then_succeeds(self, monkeypatch):
        # First attempt 503 (transient) -> retry same header set -> 200.
        session = _FakeSession([_FakeResponse(503), _FakeResponse(200)])
        _patch_session(monkeypatch, session)
        resp = make_robust_request("https://example.com")
        assert resp is not None
        assert session.calls == 2

    def test_429_retries_up_to_three_attempts(self, monkeypatch):
        # 429 is transient; one header set now gets up to 3 attempts.
        session = _FakeSession(
            [_FakeResponse(429), _FakeResponse(429), _FakeResponse(200)]
        )
        _patch_session(monkeypatch, session)
        resp = make_robust_request("https://example.com")
        assert resp is not None
        assert session.calls == 3

    def test_honors_retry_after_header(self, monkeypatch):
        slept: list[float] = []
        monkeypatch.setattr(http.time, "sleep", lambda s: slept.append(s))
        session = _FakeSession(
            [_FakeResponse(429, headers={"Retry-After": "5"}), _FakeResponse(200)]
        )
        _patch_session(monkeypatch, session)
        make_robust_request("https://example.com")
        assert slept and slept[0] == 5.0

    def test_a_403_is_not_retried(self, monkeypatch):
        # Non-transient: one call, then give up.
        session = _FakeSession([_FakeResponse(403)])
        _patch_session(monkeypatch, session)
        assert make_robust_request("https://example.com") is None
        assert session.calls == 1

    @pytest.mark.parametrize(
        ("error", "calls"),
        [
            (requests.exceptions.ConnectionError("reset"), 3),
            (requests.exceptions.ReadTimeout("slow"), 3),
            (requests.exceptions.ChunkedEncodingError("IncompleteRead"), 3),
            # The same failure on every attempt: retrying only waits.
            (requests.exceptions.SSLError("bad certificate"), 1),
            (requests.exceptions.InvalidSchema("no adapter"), 1),
            (requests.exceptions.ContentDecodingError("bad gzip"), 1),
        ],
    )
    def test_only_errors_a_retry_can_fix_are_retried(self, monkeypatch, error, calls):
        monkeypatch.setattr(http.time, "sleep", lambda s: None)
        session = _FakeSession([error] * 3)
        _patch_session(monkeypatch, session)
        assert make_robust_request("https://example.com") is None
        assert session.calls == calls


class TestSSRFGuard:
    @pytest.mark.parametrize(
        "url",
        [
            "http://169.254.169.254/latest/meta-data/",  # cloud metadata
            "http://127.0.0.1/admin",  # loopback
            "http://10.0.0.5/internal",  # RFC1918
            "http://192.168.1.1/",  # RFC1918
            "http://[::1]/",  # IPv6 loopback
            "http://0.0.0.0/",  # unspecified
            "http://[::ffff:169.254.169.254]/",  # IPv4-mapped IPv6 metadata
            # Numeric IPv4 encodings the OS resolver accepts but a plain
            # ip_address() parse would miss (all == 127.0.0.1 / metadata IP):
            "http://2130706433/admin",  # decimal 127.0.0.1
            "http://0x7f000001/admin",  # hex 127.0.0.1
            "http://017700000001/admin",  # octal 127.0.0.1
            "http://2852039166/latest/meta-data/",  # decimal 169.254.169.254
            "http://100.64.0.1/",  # shared CGNAT space, neither private nor global
        ],
    )
    def test_blocks_internal_targets_without_requesting(self, monkeypatch, url):
        # A blocked host must short-circuit BEFORE any network call is made.
        session = _FakeSession([_FakeResponse(200)])
        _patch_session(monkeypatch, session)
        assert make_robust_request(url) is None
        assert session.calls == 0

    def test_blocks_redirect_to_internal_host(self, monkeypatch):
        # An external target that 302-redirects to the metadata IP: each hop is
        # validated BEFORE connecting, so only the first request is ever made.
        meta = "http://169.254.169.254/latest/meta-data/"
        redirect = _FakeResponse(302, headers={"location": meta}, is_redirect=True)
        session = _FakeSession([redirect] * 3)
        _patch_session(monkeypatch, session)
        assert make_robust_request("https://example.com") is None
        assert session.calls == 1

    def test_a_malformed_redirect_is_refused_not_raised(self, monkeypatch):
        redirect = _FakeResponse(
            302, headers={"location": "http://[unclosed"}, is_redirect=True
        )
        session = _FakeSession([redirect] * 3)
        _patch_session(monkeypatch, session)
        assert make_robust_request("https://example.com") is None

    def test_follows_external_redirect(self, monkeypatch):
        # A redirect to another EXTERNAL host is followed to completion.
        redirect = _FakeResponse(
            302,
            headers={"location": "https://example.org/final"},
            is_redirect=True,
        )
        final = _FakeResponse(200, url="https://example.org/final")
        session = _FakeSession([redirect, final])
        _patch_session(monkeypatch, session)
        resp = make_robust_request("https://example.com")
        assert resp is not None
        assert session.calls == 2

    def test_allows_normal_external_host(self, monkeypatch):
        session = _FakeSession([_FakeResponse(200, url="https://example.com/post")])
        _patch_session(monkeypatch, session)
        assert make_robust_request("https://example.com") is not None

    def test_blocks_hostname_resolving_to_internal_ip(self, monkeypatch):
        # A hostname (not an IP literal) that resolves to the metadata IP must
        # be blocked before any network call — the DNS-resolution layer of the
        # SSRF guard. getaddrinfo is stubbed to return the metadata address.
        def fake_getaddrinfo(host, *a, **k):
            return [(2, 1, 6, "", ("169.254.169.254", 0))]

        monkeypatch.setattr(http.socket, "getaddrinfo", fake_getaddrinfo)
        session = _FakeSession([_FakeResponse(200)])
        _patch_session(monkeypatch, session)
        assert make_robust_request("http://evil.example.com/") is None
        assert session.calls == 0

    def test_a_fetch_resolves_the_host_once(self, monkeypatch):
        """The per-hop check covers the first hop, so no second check runs."""
        lookups: list[str] = []

        def fake_getaddrinfo(host, *a, **k):
            lookups.append(host)
            return [(2, 1, 6, "", ("93.184.216.34", 0))]

        monkeypatch.setattr(http.socket, "getaddrinfo", fake_getaddrinfo)
        _patch_session(monkeypatch, _FakeSession([_FakeResponse(200)]))
        assert make_robust_request("https://example.com/post") is not None
        assert lookups == ["example.com"]

    @pytest.mark.parametrize(
        "url", ["http://169.254.169.254/x.png", "http://2130706433/x.png"]
    )
    def test_an_image_on_a_blocked_host_is_never_requested(self, monkeypatch, url):
        from app.adapters.http import probe_email_image

        session = _FakeSession([_FakeResponse(200)])
        _patch_session(monkeypatch, session)
        assert probe_email_image(url) is None
        assert session.calls == 0

    def test_allows_hostname_resolving_to_public_ip(self, monkeypatch):
        def fake_getaddrinfo(host, *a, **k):
            return [(2, 1, 6, "", ("93.184.216.34", 0))]  # example.com public IP

        monkeypatch.setattr(http.socket, "getaddrinfo", fake_getaddrinfo)
        session = _FakeSession([_FakeResponse(200, url="https://example.com/post")])
        _patch_session(monkeypatch, session)
        assert make_robust_request("https://example.com") is not None


class TestHeadersAreSentAsDeclared:
    def test_the_declared_set_is_sent_verbatim_and_the_session_untouched(
        self, monkeypatch
    ):
        session = _FakeSession([_FakeResponse(200)])
        _patch_session(monkeypatch, session)
        make_robust_request("https://example.com")
        assert session.sent_headers == [http.REQUEST_HEADERS]
        assert session.headers == {}


class TestEmailRenderableImage:
    """Only image types every mail client displays are kept in a summary."""

    @pytest.fixture
    def respond(self, monkeypatch):
        from app.adapters import http

        calls: list[dict] = []

        def install(content_type="image/png", ok=True, raises=None, body=b""):
            class _Resp:
                def __init__(self):
                    self.ok = ok
                    self.headers = {"content-type": content_type}
                    self.read = 0

                def iter_content(self, chunk_size):
                    for start in range(0, len(body), chunk_size):
                        self.read += 1
                        yield body[start : start + chunk_size]

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

            def fake(session, url, headers, timeout=None, stream=False):
                calls.append({"timeout": timeout, "stream": stream})
                if raises:
                    raise raises
                return _Resp()

            monkeypatch.setattr(http, "_get_following_redirects", fake)
            return calls

        return install

    @pytest.mark.parametrize(
        "content_type", ["image/png", "image/jpeg; q=1", "image/gif"]
    )
    def test_email_safe_types_are_kept(self, respond, content_type):
        from app.adapters.http import probe_email_image

        respond(content_type)
        # Kept, with an unknown width: the fake serves no image bytes.
        assert probe_email_image("https://cdn.example.com/a") == 0

    @pytest.mark.parametrize("fmt", ["PNG", "JPEG", "GIF"])
    def test_the_width_comes_from_the_image_header(self, respond, fmt):
        import io

        from PIL import Image

        from app.adapters.http import probe_email_image

        buffer = io.BytesIO()
        Image.new("RGB", (120, 40)).save(buffer, format=fmt)
        respond(f"image/{fmt.lower()}", body=buffer.getvalue())
        assert probe_email_image("https://cdn.example.com/a") == 120

    @pytest.mark.parametrize(
        "content_type",
        ["image/webp", "image/avif", "image/svg+xml", "application/octet-stream"],
    )
    def test_types_mail_clients_do_not_show_are_dropped(self, respond, content_type):
        from app.adapters.http import probe_email_image

        respond(content_type)
        assert probe_email_image("https://cdn.example.com/a") is None

    def test_an_image_that_does_not_load_is_dropped(self, respond):
        from app.adapters.http import probe_email_image

        respond(ok=False)
        assert probe_email_image("https://cdn.example.com/a") is None

    def test_only_the_header_bytes_are_read(self, respond):
        from app.adapters import http

        respond(body=b"\x00" * (10 * http.IMAGE_HEADER_BYTES))
        response_reads = []
        original = http._image_width

        def spy(response, deadline):
            width = original(response, deadline)
            response_reads.append(response.read)
            return width

        http._image_width = spy
        try:
            assert http.probe_email_image("https://cdn.example.com/a") == 0
        finally:
            http._image_width = original
        assert response_reads == [http.IMAGE_HEADER_BYTES // (16 * 1024)]

    def test_a_header_claiming_a_huge_image_is_kept_with_unknown_width(self, respond):
        # Pillow refuses a header past its decompression-bomb limit; that must
        # not drop the image, let alone the card around it.
        import struct
        import zlib

        from app.adapters.http import probe_email_image

        def chunk(kind: bytes, data: bytes) -> bytes:
            crc = struct.pack(">I", zlib.crc32(kind + data))
            return struct.pack(">I", len(data)) + kind + data + crc

        ihdr = struct.pack(">IIBBBBB", 20000, 10000, 8, 2, 0, 0, 0)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", b"")
        respond(body=png)
        assert probe_email_image("https://cdn.example.com/a") == 0

    def test_one_short_header_only_attempt(self, respond):
        # A hung host used to cost 3 attempts x 30 s per image, with the body
        # downloaded; now one bounded attempt that reads only the headers.
        import requests

        from app.adapters.http import (
            IMAGE_PROBE_TIMEOUT_SECONDS,
            probe_email_image,
        )

        calls = respond(raises=requests.exceptions.ConnectTimeout("hung"))
        assert probe_email_image("https://cdn.example.com/a") is None
        assert calls == [{"timeout": IMAGE_PROBE_TIMEOUT_SECONDS, "stream": True}]

    def test_an_unsafe_scheme_is_never_fetched(self):
        from app.adapters.http import probe_email_image

        assert probe_email_image("javascript:alert(1)") is None


def test_no_encoding_is_requested_that_requests_cannot_decode():
    """A hand-written "br" got Brotli bytes back, which parsed to an empty page."""
    assert "accept-encoding" not in {k.lower() for k in http.REQUEST_HEADERS}


def test_a_body_that_trickles_in_is_given_up(monkeypatch):
    """Every read is quick, so the per-read timeout never fires."""
    now = iter(range(0, 10_000, 20))
    monkeypatch.setattr(http.time, "monotonic", lambda: next(now))
    monkeypatch.setattr(http.time, "sleep", lambda _s: None)
    slow = _FakeResponse(200)
    slow.chunks = [b"."] * 1000
    session = _FakeSession([slow, slow, slow])
    _patch_session(monkeypatch, session)
    assert make_robust_request("https://example.com") is None
    assert session.calls == 3
