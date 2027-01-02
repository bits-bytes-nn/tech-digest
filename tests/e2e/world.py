"""The outside world of one run on localhost: the blogs, and the AWS APIs the app calls.

Standard library only, so the same file drives a local process and the shipped container
image, which has no test tools. ``AWS_ENDPOINT_URL`` sends every boto3 client here; the
service a request is for is read from its signature.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import struct
import threading
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

BUCKET = "e2e-bucket"
PREFIX = "tech-digest"
MODELS = (
    "openai.gpt-6.2-sol",
    "anthropic.claude-sonnet-5-6",
    "anthropic.claude-haiku-5-5",
)
# What overflows a phone: more columns than it has room for.
WIDE_TABLE = "<table>" + "<tr>" + "<td>ap-northeast-2</td>" * 8 + "</tr></table>"
SENTENCE = (
    "이 기능은 요청을 두 단계로 나눠 처리하고, 단계마다 실패 원인을 따로 기록합니다. "
)


@dataclass
class Article:
    key: str
    title: str
    score: float
    published: str
    impact: int = 2

    def page(self) -> str:
        prose = "".join(
            f"<p>Paragraph {i} of {self.key} explains how the feature works.</p>"
            for i in range(30)
        )
        return (
            f"<article><h1>{self.title}</h1><p>marker:{self.key}</p>"
            f'<figure><img src="/img/{self.key}.png" alt="diagram"></figure>'
            f'<p><a href="/guide/{self.key}">Guide</a></p>'
            f"{prose}<pre><code>run --{self.key}</code></pre></article>"
        )


@dataclass
class World:
    articles: list[Article]
    recipients: list[str]
    #: Feed paths that answer with an HTTP error.
    broken_feeds: set[str] = field(default_factory=set)
    #: Article keys whose summary the model refuses.
    failing_summaries: set[str] = field(default_factory=set)
    #: Object keys S3 refuses to store.
    denied_keys: set[str] = field(default_factory=set)
    #: Addresses SES rejects.
    rejected: set[str] = field(default_factory=set)

    _greetings: Iterator[int] = field(default_factory=itertools.count)
    objects: dict[str, bytes] = field(default_factory=dict)
    mails: list[tuple[str, str]] = field(default_factory=list)
    alerts: list[tuple[str, str]] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    model_calls: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        listed = "\n".join(self.recipients).encode()
        self.objects[f"{PREFIX}/recipients/recipients-dev.txt"] = listed

    def __enter__(self) -> World:
        world = self

        class Handler(_Handler):
            pass

        Handler.world = world
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()

    # -- the blogs ------------------------------------------------------------
    def feed(self) -> str:
        items = "".join(
            f"<item><title>{a.title}</title><link>{self.url}/post/{a.key}</link>"
            f"<pubDate>{format_datetime(datetime.fromisoformat(a.published))}</pubDate>"
            f"<description>Teaser of {a.key}.</description></item>"
            for a in self.articles
        )
        return f'<rss version="2.0"><channel><title>Blog</title>{items}</channel></rss>'

    def article_in(self, text: str) -> Article:
        [match] = [a for a in self.articles if f"marker:{a.key}" in text]
        return match

    # -- the models -----------------------------------------------------------
    def answer(self, prompt: str) -> str:
        """What the model for this prompt's step replies."""
        if "<ranking>" in prompt:
            ids = re.findall(r'"id":\s*"?(\w+)', prompt)
            return f"<ranking>{', '.join(ids)}</ranking>"
        if "fact checker" in prompt:
            draft = prompt.split("<draft>", 1)[1].split("</draft>", 1)[0]
            return f"<summary>{draft}</summary>"
        if "<score>" in prompt:
            a = self.article_in(prompt)
            return (
                f"<reason>fixed</reason><score>{a.score:.2f}</score>"
                f"<product>none</product><impact>{a.impact}</impact>"
            )
        if "<one_liner>" in prompt:
            a = self.article_in(prompt)
            if a.key in self.failing_summaries:
                raise _ApiError(400, "ValidationException", "refused")
            return (
                "<summary><h3>📌 왜 이 아티클에 주목해야 하나요?</h3>"
                f"<p>{a.key}: {SENTENCE * 6}</p><h3>🛠️ 기술적 심층 분석</h3>"
                f'<figure><img src="{self.url}/img/{a.key}.png" alt="구성도">'
                f"<figcaption>두 단계의 순서입니다.</figcaption></figure>"
                f"<p>{SENTENCE * 20}</p>{WIDE_TABLE}"
                f"<pre><code>run --{a.key}{' --option=value' * 20}</code></pre></summary>"
                f"<one_liner>{a.key} 기능은 요청을 두 단계로 나눠 실패 원인을 따로 기록합니다."
                "</one_liner><tags>Batch, Retry</tags>"
                f'<urls><a href="{self.url}/guide/{a.key}">Guide</a></urls>'
            )
        if "title case" in prompt:
            titles = re.search(r"\[.*?\]", prompt.split("**TITLES", 1)[1], re.S)
            return titles.group(0) if titles else "[]"
        if "Peccy" in prompt:
            return (
                # Never twice the same, as a real model: two builds must differ.
                f"안녕 친구들! 난 Peccy야 😎 {next(self._greetings)} "
                + "이번 주는 처리 단계를 나눈 기능을 봤어. " * 4
            )
        raise _ApiError(400, "ValidationException", "no answer for this prompt")


class _ApiError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code = status, code


def _etag(body: bytes) -> str:
    return f'"{hashlib.sha256(body).hexdigest()[:32]}"'


def _png(width: int = 800, height: int = 40) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(kind + data))
        return struct.pack(">I", len(data)) + kind + data + crc

    rows = b"".join(b"\0" + b"\x80" * width for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


class _Handler(BaseHTTPRequestHandler):
    world: World
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _reply(
        self,
        status: int,
        body: bytes | str = b"",
        kind: str = "text/html",
        etag: str = "",
    ) -> None:
        data = body.encode() if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        if etag:
            self.send_header("ETag", etag)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _handle(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        path = unquote(urlparse(self.path).path)
        signed = re.search(
            r"Credential=[^/]+/\d+/[\w-]+/([\w-]+)/",
            self.headers.get("Authorization", ""),
        )
        if not signed:
            self._blog(path)
            return
        service = signed.group(1)
        try:
            getattr(self, f"_{service.replace('-', '_')}", self._unknown)(path, body)
        except _ApiError as e:
            self.send_response(e.status)
            data = json.dumps({"message": str(e)}).encode()
            self.send_header("x-amzn-ErrorType", e.code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    do_GET = do_PUT = do_POST = do_HEAD = _handle

    def _unknown(self, path: str, body: bytes) -> None:
        self.world.unexpected.append(f"{self.command} {path}")
        self._reply(500)

    def _blog(self, path: str) -> None:
        keys = {a.key: a for a in self.world.articles}
        name = path.rsplit("/", 1)[-1]
        if path in self.world.broken_feeds:
            self._reply(500)
        elif path == "/feed":
            self._reply(200, self.world.feed(), "application/rss+xml")
        elif path == "/quiet":
            empty = '<rss version="2.0"><channel><item><title>Old</title><link>'
            empty += (
                f"{self.world.url}/post/old</link><pubDate>Mon, 01 Jan 2024 00:00:00 "
            )
            self._reply(200, f"{empty}GMT</pubDate></item></channel></rss>")
        elif path.startswith("/post/") and name in keys:
            self._reply(200, f"<html><body>{keys[name].page()}</body></html>")
        elif path.startswith("/img/"):
            self._reply(200, _png(), "image/png")
        else:
            self._unknown(path, b"")

    def _s3(self, path: str, body: bytes) -> None:
        with self.world.lock:  # conditional writes are atomic in S3
            self._s3_locked(path, body)

    def _s3_locked(self, path: str, body: bytes) -> None:
        key = path.removeprefix(f"/{BUCKET}/")
        stored = self.world.objects.get(key)
        if self.command == "PUT":
            if key in self.world.denied_keys:
                code = "<Error><Code>AccessDenied</Code></Error>"
                self._reply(403, code, "application/xml")
                return
            wanted = self.headers.get("If-Match")
            taken = self.headers.get("If-None-Match") == "*" and stored is not None
            if taken or (wanted and wanted != _etag(stored or b"")):
                code = "<Error><Code>PreconditionFailed</Code></Error>"
                self._reply(412, code, "application/xml")
                return
            self.world.objects[key] = body
            self._reply(200, etag=_etag(body))
        elif stored is not None:
            self._reply(200, stored, "application/octet-stream", etag=_etag(stored))
        else:
            self._reply(404, "<Error><Code>NoSuchKey</Code></Error>", "application/xml")

    def _ses(self, path: str, body: bytes) -> None:
        if path.startswith("/v2/email/suppression"):
            self._reply(
                200, '{"SuppressedDestinationSummaries": []}', "application/json"
            )
            return
        form = parse_qs(body.decode())
        address = form["Destinations.member.1"][0]
        if address in self.world.rejected:
            self._reply(
                400,
                "<ErrorResponse><Error><Type>Sender</Type><Code>MessageRejected</Code>"
                "<Message>rejected</Message></Error></ErrorResponse>",
                "text/xml",
            )
            return
        self.world.mails.append((address, form["RawMessage.Data"][0]))
        self._reply(
            200,
            "<SendRawEmailResponse><SendRawEmailResult><MessageId>m</MessageId>"
            "</SendRawEmailResult></SendRawEmailResponse>",
            "text/xml",
        )

    def _sns(self, path: str, body: bytes) -> None:
        form = parse_qs(body.decode())
        self.world.alerts.append((form["Subject"][0], form["Message"][0]))
        self._reply(
            200,
            "<PublishResponse><PublishResult><MessageId>m</MessageId></PublishResult>"
            "</PublishResponse>",
            "text/xml",
        )

    def _bedrock(self, path: str, body: bytes) -> None:
        if path == "/inference-profiles":
            # The system profiles exist; this project has created none of its own.
            system = "APPLICATION" not in self.path
            ids = [f"global.{m}" for m in MODELS] if system else []
            listed = [{"inferenceProfileId": i} for i in ids]
            reply = json.dumps({"inferenceProfileSummaries": listed})
            self._reply(200, reply, "application/json")
        elif path.endswith("/converse"):
            request = json.loads(body)
            blocks = [*request.get("system", [])]
            for message in request["messages"]:
                blocks += message["content"]
            self.world.model_calls += 1
            text = self.world.answer("\n".join(b.get("text", "") for b in blocks))
            reply = {
                "output": {
                    "message": {"role": "assistant", "content": [{"text": text}]}
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
                "metrics": {"latencyMs": 1},
            }
            self._reply(200, json.dumps(reply), "application/json")
        else:
            self._unknown(path, body)
