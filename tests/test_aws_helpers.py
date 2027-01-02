"""Tests for the AWS adapter — pure logic around boto3 (SES MIME building, S3
key/prefix handling, 404-vs-error branches, batch polling state machine).
Uses fake boto clients; no real AWS."""

from __future__ import annotations

import email
from types import SimpleNamespace

import pytest
from botocore.exceptions import (
    ClientError,
    EndpointConnectionError,
    NoCredentialsError,
    ReadTimeoutError,
)

from app.adapters.aws import (
    S3ObjectStore,
    get_ssm_param_value,
    html_to_text,
    send_email,
    submit_batch_job,
    wait_for_batch_job_completion,
)
from app.domain.errors import ObjectChanged


def _client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}}, "Op")


class _FakeSession:
    def __init__(self, client):
        self._client = client

    def client(self, service):
        return self._client


# --------------------------------------------------------------------------- #
# send_email
# --------------------------------------------------------------------------- #
class _FakeSES:
    def __init__(self):
        self.sent: list[dict] = []

    def send_raw_email(self, **kwargs):
        self.sent.append(kwargs)
        return {"MessageId": "msg-123"}


class TestSendEmail:
    def test_no_recipients_returns_false(self):
        ses = _FakeSES()
        ok = send_email(_FakeSession(ses), "subj", "a@b.com", [], "<p>x</p>")
        assert ok is False
        assert ses.sent == []

    def test_sends_html_multipart(self):
        ses = _FakeSES()
        ok = send_email(
            _FakeSession(ses),
            "subj",
            "from@example.com",
            ["to@example.com"],
            "<p>hi</p>",
        )
        assert ok is True
        raw = ses.sent[0]["RawMessage"]["Data"]
        assert "text/html" in raw
        assert ses.sent[0]["Source"] == "from@example.com"
        assert ses.sent[0]["Destinations"] == ["to@example.com"]

    def test_message_id_when_sender_lacks_at(self):
        ses = _FakeSES()
        # Sender without '@' must still build a valid Message-ID (no crash).
        ok = send_email(
            _FakeSession(ses), "s", "no-at-sign", ["to@example.com"], "<p>x</p>"
        )
        assert ok is True
        assert "Message-ID" in ses.sent[0]["RawMessage"]["Data"]

    def test_client_error_returns_false(self):
        class _Boom:
            def send_raw_email(self, **kwargs):
                raise _client_error("MessageRejected")

        ok = send_email(_FakeSession(_Boom()), "s", "a@b.com", ["c@d.com"], "<p>x</p>")
        assert ok is False

    def test_a_rejected_address_is_masked_in_the_log(self, caplog, propagating_logger):
        class _Rejects:
            def send_raw_email(self, **kwargs):
                raise ClientError(
                    {
                        "Error": {
                            "Code": "MessageRejected",
                            "Message": "Email address is not verified: reader@corp.example",
                        }
                    },
                    "SendRawEmail",
                )

        ok = send_email(
            _FakeSession(_Rejects()),
            "s",
            "a@b.com",
            ["reader@corp.example"],
            "<p>x</p>",
        )
        assert ok is False
        assert "reader@corp.example" not in caplog.text
        assert "r***@corp.example" in caplog.text

    @pytest.mark.parametrize(
        "code", ["AccountSendingPausedException", "AccessDenied", "ExpiredToken"]
    )
    def test_an_account_wide_refusal_stops_the_run(self, code):
        """Every recipient would fail the same way; trying each in turn only
        produced 85 error lines and a run that exited 0."""
        from app.adapters.aws import MailServiceUnavailableError

        class _Paused:
            def send_raw_email(self, **kwargs):
                raise _client_error(code)

        with pytest.raises(MailServiceUnavailableError):
            send_email(_FakeSession(_Paused()), "s", "a@b.com", ["c@d.com"], "<p>x</p>")

    def test_connection_error_returns_false(self):
        # Not a ClientError: once botocore's own retries are spent, a dropped
        # connection surfaces as BotoCoreError, which used to escape and abort
        # the send loop for every recipient after this one.
        from botocore.exceptions import EndpointConnectionError

        class _Down:
            def send_raw_email(self, **kwargs):
                raise EndpointConnectionError(endpoint_url="https://email")

        ok = send_email(_FakeSession(_Down()), "s", "a@b.com", ["c@d.com"], "<p>x</p>")
        assert ok is False

    def test_list_unsubscribe_header_present(self):
        """Bulk-sender reputation systems expect an opt-out header on newsletter
        mail; without one the reader's only lever is the spam button, which is
        what actually damages the sending identity."""
        ses = _FakeSES()
        send_email(
            _FakeSession(ses),
            "subj",
            "digest@example.com",
            ["to@example.com"],
            "<p>hi</p>",
        )
        raw = ses.sent[0]["RawMessage"]["Data"]
        assert (
            "List-Unsubscribe: <mailto:digest@example.com?subject=unsubscribe>" in raw
        )

    def test_plain_text_alternative_precedes_html(self):
        """An HTML-only message reads as bulk mail to spam filters and shows
        nothing in a text-only client. The last alternative is the preferred
        one, so the plain part goes first."""
        ses = _FakeSES()
        html = (
            "<html><head><title>Issue</title><style>p {color: red}</style></head>"
            '<body><div style="display: none; max-height: 0">preheader</div>'
            '<h1>Weekly Digest</h1><h2 class="card-title">First Title</h2>'
            "<p>Body <strong>bold</strong> text.</p>"
            '<a href="https://example.com/a">Read the original</a>'
            "<h2>Second Title</h2><p>More.</p></body></html>"
        )
        send_email(_FakeSession(ses), "s", "a@b.com", ["c@d.com"], html)
        message = email.message_from_string(ses.sent[0]["RawMessage"]["Data"])
        assert message.get_content_type() == "multipart/alternative"
        parts = [p for p in message.walk() if not p.is_multipart()]
        assert [p.get_content_type() for p in parts] == ["text/plain", "text/html"]
        text = parts[0].get_payload(decode=True).decode("utf-8")
        assert parts[1].get_payload(decode=True).decode("utf-8") == html
        assert "First Title" in text
        assert "Second Title" in text
        assert "Body bold text." in text
        assert "Read the original (https://example.com/a)" in text
        for gone in ("preheader", "color: red", "<", "Issue"):
            assert gone not in text


class TestHtmlToText:
    def test_blocks_become_lines_and_blank_runs_collapse(self):
        html = "<div><p>One</p>\n\n\n<p>Two<br>Three</p></div><ul><li>a</li><li>b</li></ul>"
        assert html_to_text(html) == "One\n\nTwo\nThree\n\n• a\n\n• b\n"

    def test_code_keeps_its_indentation_and_tables_their_cells(self):
        html = (
            "<pre><code>if x:\n    print(y)\n</code></pre>"
            '<table class="table-bordered"><tr><th>Case</th><th>Time</th></tr>'
            "<tr><td>A</td><td>48 s</td></tr></table><ol><li>first</li></ol>"
        )
        text = html_to_text(html)
        assert "if x:\n    print(y)" in text
        assert "Case | Time" in text and "A | 48 s" in text
        assert "1. first" in text

    def test_link_whose_text_is_its_url_is_not_repeated(self):
        html = '<a href="https://example.com/x">https://example.com/x</a>'
        assert html_to_text(html) == "https://example.com/x\n"

    def test_no_unsubscribe_header_without_a_usable_address(self):
        ses = _FakeSES()
        send_email(_FakeSession(ses), "s", "no-at-sign", ["to@example.com"], "<p>x</p>")
        assert "List-Unsubscribe" not in ses.sent[0]["RawMessage"]["Data"]


# --------------------------------------------------------------------------- #
# get_ssm_param_value
# --------------------------------------------------------------------------- #
class TestGetSsmParam:
    def test_returns_value(self):
        class _SSM:
            def get_parameter(self, **kwargs):
                return {"Parameter": {"Value": "secret"}}

        assert get_ssm_param_value(_FakeSession(_SSM()), "/p/x") == "secret"

    def test_raises_on_client_error(self):
        class _SSM:
            def get_parameter(self, **kwargs):
                raise _client_error("ParameterNotFound")

        with pytest.raises(ClientError):
            get_ssm_param_value(_FakeSession(_SSM()), "/p/x")


# --------------------------------------------------------------------------- #
# submit_batch_job + wait_for_batch_job_completion
# --------------------------------------------------------------------------- #
class TestSubmitBatchJob:
    def test_returns_job_id(self):
        class _Batch:
            def submit_job(self, **kwargs):
                return {"jobId": "job-1"}

        assert submit_batch_job(_FakeSession(_Batch()), "n", "q", "d") == "job-1"

    def test_returns_none_on_error(self):
        class _Batch:
            def submit_job(self, **kwargs):
                raise _client_error("ClientException")

        assert submit_batch_job(_FakeSession(_Batch()), "n", "q", "d") is None


class _FakeClock:
    """``time`` for the AWS adapter: sleeping advances the clock instead of waiting."""

    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def fake_clock(monkeypatch) -> _FakeClock:
    from app.adapters import aws

    clock = _FakeClock()
    monkeypatch.setattr(aws, "time", clock)
    return clock


class TestWaitForBatchJob:
    def test_succeeded(self):
        class _Batch:
            def describe_jobs(self, jobs):
                return {"jobs": [{"status": "SUCCEEDED"}]}

        assert wait_for_batch_job_completion(_FakeSession(_Batch()), "job-1") is True

    def test_failed(self):
        class _Batch:
            def describe_jobs(self, jobs):
                return {"jobs": [{"status": "FAILED", "statusReason": "OOM"}]}

        assert wait_for_batch_job_completion(_FakeSession(_Batch()), "job-1") is False

    def test_a_job_not_yet_visible_is_polled_again_not_failed(self):
        # Right after submit describe_jobs can return no jobs. Reporting that as
        # a failure made run_batch exit 1 while the job went on to send.
        responses = iter(
            [{"jobs": []}, {"jobs": [{}]}, {"jobs": [{"status": "SUCCEEDED"}]}]
        )

        class _Batch:
            def describe_jobs(self, jobs):
                return next(responses)

        assert (
            wait_for_batch_job_completion(
                _FakeSession(_Batch()), "job-1", poll_interval_seconds=0
            )
            is True
        )

    def test_a_permanent_client_error_returns_false(self, fake_clock):
        class _Batch:
            def describe_jobs(self, jobs):
                raise _client_error("AccessDeniedException")

        assert wait_for_batch_job_completion(_FakeSession(_Batch()), "job-1") is False
        assert fake_clock.sleeps == []

    @pytest.mark.parametrize(
        "error",
        [
            _client_error("TooManyRequestsException"),
            _client_error("ThrottlingException"),
            _client_error("ServerException"),
            EndpointConnectionError(endpoint_url="https://batch.example"),
            ReadTimeoutError(endpoint_url="https://batch.example"),
        ],
        ids=["too-many-requests", "throttling", "server", "connection", "read-timeout"],
    )
    def test_a_transient_error_keeps_polling(self, fake_clock, error):
        # A throttled status call says nothing about the job: returning False here
        # made run_batch report "failed" while the job went on to send.
        calls = iter([error, error])

        class _Batch:
            def describe_jobs(self, jobs):
                raised = next(calls, None)
                if raised is not None:
                    raise raised
                return {"jobs": [{"status": "SUCCEEDED"}]}

        assert (
            wait_for_batch_job_completion(
                _FakeSession(_Batch()), "job-1", poll_interval_seconds=30
            )
            is True
        )
        assert fake_clock.sleeps == [30, 30]

    def test_a_non_transient_botocore_error_returns_false(self, fake_clock):
        class _Batch:
            def describe_jobs(self, jobs):
                raise NoCredentialsError()

        assert wait_for_batch_job_completion(_FakeSession(_Batch()), "job-1") is False

    def test_transient_errors_stop_at_the_timeout(self, fake_clock):
        class _Batch:
            def describe_jobs(self, jobs):
                raise _client_error("TooManyRequestsException")

        assert (
            wait_for_batch_job_completion(
                _FakeSession(_Batch()),
                "job-1",
                poll_interval_seconds=30,
                timeout_seconds=100,
            )
            is False
        )
        # Polls at t=0, 30, 60, 90; t=120 is past the deadline.
        assert fake_clock.sleeps == [30, 30, 30, 30]

    def test_a_job_still_running_at_the_timeout_returns_false(self, fake_clock):
        class _Batch:
            def describe_jobs(self, jobs):
                return {"jobs": [{"status": "RUNNING"}]}

        assert (
            wait_for_batch_job_completion(
                _FakeSession(_Batch()),
                "job-1",
                poll_interval_seconds=60,
                timeout_seconds=100,
            )
            is False
        )
        assert fake_clock.sleeps == [60, 60]

    def test_waiter_outlasts_the_longest_possible_job(self):
        """The waiter must not give up before the job it waits on can, or a long
        but healthy run is reported as failed and exits non-zero."""
        from app.adapters.aws import DEFAULT_BATCH_TIMEOUT
        from app.domain.constants import (
            BATCH_ATTEMPT_TIMEOUT_MINUTES,
            BATCH_ATTEMPTS,
            BATCH_RUNNABLE_LIMIT_MINUTES,
        )

        longest_job_seconds = 60 * (
            BATCH_RUNNABLE_LIMIT_MINUTES
            + BATCH_ATTEMPTS * BATCH_ATTEMPT_TIMEOUT_MINUTES
        )
        assert DEFAULT_BATCH_TIMEOUT > longest_job_seconds


class TestPlainTextPart:
    def test_titles_are_set_off_and_captions_go_with_their_images(self):
        text = html_to_text(
            "<h2>First</h2><p>intro</p><h3>Section</h3><figure><img src='x'>"
            "<figcaption>the circled one</figcaption></figure><p>body</p>"
            "<h2>Second</h2><p><a href='mailto:me@example.com'>me@example.com</a></p>"
        )
        rule = "-" * 40
        assert text == (
            f"{rule}\nFirst\n\nintro\n\nSection\n\nbody\n\n"
            f"{rule}\nSecond\n\nme@example.com\n"
        )


# --------------------------------------------------------------------------- #
# S3ObjectStore
# --------------------------------------------------------------------------- #
class _FakeBucket:
    """One bucket with S3's conditional writes, or one that fails every call."""

    def __init__(self, objects=None, error: ClientError | None = None):
        self.objects: dict[str, bytes] = dict(objects or {})
        self.error = error
        self.types: dict[str, str] = {}

    def _etag(self, key: str) -> str:
        return f'"{hash(self.objects[key])}"'

    def get_object(self, Bucket, Key):
        if self.error or Key not in self.objects:
            raise self.error or _client_error("NoSuchKey")
        body = self.objects[Key]
        return {"Body": SimpleNamespace(read=lambda: body), "ETag": self._etag(Key)}

    def put_object(
        self, Bucket, Key, Body, ContentType, IfMatch=None, IfNoneMatch=None
    ):
        if self.error:
            raise self.error
        exists = Key in self.objects
        if (IfNoneMatch and exists) or (
            IfMatch and not (exists and IfMatch == self._etag(Key))
        ):
            raise _client_error("PreconditionFailed")
        self.objects[Key] = Body
        self.types[Key] = ContentType
        return {"ETag": self._etag(Key)}


def _store(bucket: _FakeBucket) -> S3ObjectStore:
    return S3ObjectStore(_FakeSession(bucket), "bucket")


class TestS3ObjectStore:
    @pytest.mark.parametrize(
        ("prefix", "key"), [("/news/", "news/a.html"), ("", "a.html")]
    )
    def test_upload_joins_the_prefix_and_sets_the_type(self, tmp_path, prefix, key):
        (tmp_path / "a.html").write_text("x")
        bucket = _FakeBucket()
        assert _store(bucket).upload(tmp_path / "a.html", prefix)
        assert bucket.objects == {key: b"x"} and bucket.types[key] == "text/html"

    def test_a_new_upload_never_replaces(self, tmp_path):
        (tmp_path / "a.html").write_text("rebuilt")
        bucket = _FakeBucket({"a.html": b"what readers got"})
        with pytest.raises(ObjectChanged):
            _store(bucket).upload(tmp_path / "a.html", new=True)
        assert bucket.objects["a.html"] == b"what readers got"

    def test_download(self, tmp_path):
        out = tmp_path / "sub" / "out.txt"
        assert _store(_FakeBucket({"k": b"data"})).download("k", out)
        assert out.read_bytes() == b"data"
        assert not _store(_FakeBucket()).download("k", tmp_path / "none")
        assert not (tmp_path / "none").exists()

    @pytest.mark.parametrize(
        "bucket",
        [
            _FakeBucket(),
            _FakeBucket(error=_client_error("AccessDenied")),
            _FakeBucket({"k": b"{not json"}),
            _FakeBucket({"k": b'["a list"]'}),
            _FakeBucket({"k": b"\xff\xfe not utf-8"}),
        ],
        ids=["absent", "denied", "malformed", "not-an-object", "undecodable"],
    )
    def test_no_usable_json_is_none(self, bucket):
        """The ledger fails open: every way of not getting an answer looks the same,
        because withholding an issue is worse than repeating one."""
        assert _store(bucket).read_json("k") is None

    def test_json_round_trip_keeps_non_ascii(self):
        bucket = _FakeBucket()
        assert _store(bucket).write_json("k", {"delivered": ["가@example.com"]})
        assert "가@example.com" in bucket.objects["k"].decode("utf-8")
        assert _store(bucket).read_json("k") == {"delivered": ["가@example.com"]}

    def test_a_failed_write_is_false(self):
        denied = _FakeBucket(error=_client_error("AccessDenied"))
        assert not _store(denied).write_json("k", {})

    @pytest.mark.parametrize("before", [{}, {"k": b"{}"}], ids=["absent", "present"])
    def test_two_writers_who_read_the_same_version_conflict(self, before):
        bucket = _FakeBucket(before)
        first, second = _store(bucket), _store(bucket)
        first.read_json("k")
        second.read_json("k")
        assert first.write_json("k", {"by": 1}) and first.write_json("k", {"by": 2})
        with pytest.raises(ObjectChanged):
            second.write_json("k", {"by": 3})
        assert first.read_json("k") == {"by": 2}


class TestSuppressedDestinations:
    class _Client:
        def __init__(self, pages=None, error=None):
            self.pages, self.error, self.calls = list(pages or []), error, []

        def list_suppressed_destinations(self, **kwargs):
            self.calls.append(kwargs)
            if self.error:
                raise self.error
            return self.pages.pop(0)

    class _Session:
        def __init__(self, client):
            self._client = client

        def client(self, name):
            assert name == "sesv2"
            return self._client

    def test_follows_pages_and_lowercases(self):
        from app.adapters.aws import suppressed_destinations

        client = self._Client(
            [
                {
                    "SuppressedDestinationSummaries": [{"EmailAddress": "A@x.com"}],
                    "NextToken": "t1",
                },
                {"SuppressedDestinationSummaries": [{"EmailAddress": "b@x.com"}]},
            ]
        )
        assert suppressed_destinations(self._Session(client)) == {"a@x.com", "b@x.com"}
        assert client.calls == [{}, {"NextToken": "t1"}]

    def test_a_read_failure_suppresses_nobody(self):
        from botocore.exceptions import ClientError

        from app.adapters.aws import suppressed_destinations

        error = ClientError({"Error": {"Code": "AccessDenied"}}, "List")
        assert (
            suppressed_destinations(self._Session(self._Client(error=error))) == set()
        )
