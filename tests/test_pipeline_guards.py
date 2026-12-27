"""Guards on the paths between a built issue and a reader's inbox.

Each test pins a failure that used to be silent or to reach the wrong people: a
test send falling back to the full list, a failed run exiting 0, a duplicate
address, an alert error aborting delivery, a greeting error losing the issue,
and test runs writing into the real log file. Fake sessions only — no AWS.
"""

from __future__ import annotations

import logging
import re
import runpy
import sys
from pathlib import Path

import pytest

from app import main, run_batch
from app.application import alerts, delivery, pipeline
from app.application.delivery import DeliveryOutcome
from app.domain.constants import Language


class TestRunBatchRecipients:
    def test_only_invalid_addresses_refuse_to_fall_back(self, monkeypatch):
        # "--recipients" with nothing valid used to become "null", which means
        # "everyone on the S3 list". It must stop before anything is submitted.
        from app.configs import Config

        class _Submitted(BaseException):
            """Not an Exception, so run_batch's own handler cannot swallow it."""

        def _reached(*args, **kwargs):
            raise _Submitted

        monkeypatch.setattr(Config, "load", classmethod(_reached))
        monkeypatch.setattr(
            sys,
            "argv",
            ["run_batch.py", "--stage", "dev", "--recipients", "me@exmaple", "bad"],
        )
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(run_batch.__file__, run_name="__main__")
        assert exc.value.code == 1


class TestCliExitCode:
    @pytest.mark.parametrize(("status", "code"), [(200, 0), (500, 1)])
    def test_exit_code_follows_the_handler(self, monkeypatch, status, code):
        events = []

        def handler(event, context):
            events.append(event)
            return {"statusCode": status, "body": ""}

        monkeypatch.setattr(main, "handler", handler)
        assert main.cli(["--recipients", "me@example.com", "you@example.com"]) == code
        assert events[0]["RECIPIENTS"] == "me@example.com,you@example.com"

    def test_null_sentinels_mean_no_override(self, monkeypatch):
        events = []
        monkeypatch.setattr(
            main, "handler", lambda e, c: events.append(e) or {"statusCode": 200}
        )
        main.cli(["--end-date", "null", "--language", "null", "--recipients", "null"])
        assert events[0] == {"END_DATE": None, "LANGUAGE": None, "RECIPIENTS": None}


class TestUniqueRecipients:
    def test_case_insensitive_and_first_spelling_kept(self):
        assert delivery._unique(["A@x.com", "b@x.com", "a@x.com", " b@x.com"]) == [
            "A@x.com",
            "b@x.com",
        ]


class TestAlertsNeverAbortDelivery:
    def test_publish_error_is_logged_not_raised(self, caplog):
        class _BrokenPublisher:
            def publish(self, subject, message):
                raise RuntimeError("throttled")

        with caplog.at_level(logging.ERROR, logger="app"):
            alerts._publish_alarm(
                _BrokenPublisher(),
                project="p",
                event="Crawl Health",
                status="ALERT",
                fields={"a": "b"},
            )
        assert "Could not publish" in caplog.text


class TestGreetingFailureKeepsTheIssue:
    @pytest.mark.parametrize("language", [Language.KO, Language.EN])
    def test_fixed_intro_in_the_issues_language(self, monkeypatch, tmp_path, language):
        class _FailingGreeter:
            def __init__(self, *args, **kwargs):
                pass

            def greet(self, context=None):
                raise RuntimeError("Bedrock unavailable")

        monkeypatch.setattr(pipeline, "Greeter", _FailingGreeter)
        monkeypatch.setattr(
            pipeline,
            "_save_greeting_to_file",
            lambda *a: pytest.fail("nothing to save"),
        )

        class _Config:
            class summarization:
                greeting_model_id = "unused"

        intro = pipeline._generate_greeting(
            [], "2026-10-10", _Config(), lambda: None, language, tmp_path
        )
        assert intro == pipeline.FALLBACK_INTRO[language]


class TestGreetingContext:
    def test_the_greeting_sees_the_summary_opening_not_only_the_lede(
        self, monkeypatch, tmp_path
    ):
        from app.domain.post import Post

        seen = {}

        class _Greeter:
            def __init__(self, *args, **kwargs):
                pass

            def greet(self, context=None):
                seen["context"] = context
                return "hi"

        monkeypatch.setattr(pipeline, "Greeter", _Greeter)
        monkeypatch.setattr(pipeline, "_save_greeting_to_file", lambda *a: None)

        class _Config:
            class summarization:
                greeting_model_id = "unused"

        post = Post(
            title="SOCI images",
            link="https://x.example/s",
            published_date="2026-10-28",
            one_liner="Image pulls drop from minutes to seconds.",
            summary="<h3>📌 개요</h3><p>Lazy loading <em>starts</em> jobs early.</p><p>x</p>",
        )
        pipeline._generate_greeting(
            [post], "2026-10-31", _Config(), lambda: None, Language.KO, tmp_path
        )
        assert "Image pulls drop from minutes to seconds." in seen["context"]
        assert "summary opening: Lazy loading starts jobs early." in seen["context"]


class TestTitleCaseFailureKeepsTheTitles:
    def test_an_unavailable_caser_leaves_titles_alone(self, monkeypatch):
        from app.domain.post import Post

        def _broken(*args, **kwargs):
            raise ValueError("Unsupported model ID")

        monkeypatch.setattr(pipeline, "TitleCaser", _broken)

        class _Config:
            class summarization:
                greeting_model_id = "unused"

        post = Post(
            title="a guide", link="https://x.example/p", published_date="2026-10-09"
        )
        pipeline._title_case_titles([post], _Config(), lambda: None)
        assert post.title == "a guide"

    def test_recased_titles_replace_the_feed_titles_in_order(self, monkeypatch):
        from app.domain.post import Post

        class _Caser:
            def __init__(self, *args, **kwargs):
                pass

            def recase(self, titles):
                return [t.title() for t in titles]

        monkeypatch.setattr(pipeline, "TitleCaser", _Caser)

        class _Config:
            class summarization:
                greeting_model_id = "unused"

        posts = [
            Post(title=t, link=f"https://x.example/{i}", published_date="2026-10-09")
            for i, t in enumerate(["first post", "second post"])
        ]
        pipeline._title_case_titles(posts, _Config(), lambda: None)
        assert [p.title for p in posts] == ["First Post", "Second Post"]


class TestTestRunsKeepOutOfTheLogFile:
    def test_no_file_handler_under_pytest(self):
        from app.logger import configure_logger

        configured = configure_logger("tech-digest-probe")
        assert not any(isinstance(h, logging.FileHandler) for h in configured.handlers)


class TestLogFileOutsideAws:
    """A local run keeps a dated log file; reconfiguring must not stack handlers."""

    @pytest.fixture
    def logs_root(self, monkeypatch, tmp_path):
        # The module, not the `logger` object it defines under the same name.
        logger_module = sys.modules["app.logger"]
        # _file_handler places logs/ under the repo root; point that at a tmp tree
        # instead of the real logs/.
        monkeypatch.setattr(logger_module, "REPO_ROOT", tmp_path.resolve())
        monkeypatch.delenv("LOG_TO_FILE", raising=False)
        yield tmp_path.resolve()
        probe = logging.getLogger("tech-digest-file-probe")
        for handler in probe.handlers:
            handler.close()
        probe.handlers.clear()

    def test_exactly_one_file_handler_in_the_logs_dir(self, logs_root):
        from app.domain.constants import LocalPaths
        from app.logger import configure_logger

        configure_logger("tech-digest-file-probe")
        configured = configure_logger("tech-digest-file-probe")
        [file_handler] = [
            h for h in configured.handlers if isinstance(h, logging.FileHandler)
        ]
        path = Path(file_handler.baseFilename)
        assert path.parent == logs_root / LocalPaths.LOGS_DIR.value
        configured.info("probe line")
        file_handler.flush()
        assert "probe line" in path.read_text(encoding="utf-8")

    def test_no_file_handler_in_aws(self, logs_root, monkeypatch):
        from app.logger import configure_logger

        monkeypatch.setenv("AWS_BATCH_JOB_ID", "job-1")
        configured = configure_logger("tech-digest-file-probe")
        assert not any(isinstance(h, logging.FileHandler) for h in configured.handlers)


class TestRecipientsOverrideInTheContainer:
    """The container entrypoint's own guard, independent of run_batch."""

    class _Cfg:
        class resources:
            stage = "dev"
            s3_bucket_name = "bucket"
            s3_prefix = "tech-digest"
            profile_name = None
            default_region_name = "ap-northeast-2"
            bedrock_region_name = "us-west-2"
            project_name = "tech-digest"

        class newsletter:
            send_emails = True

    def test_an_all_invalid_override_never_falls_back_to_the_list(self, tmp_path):
        downloads = []

        class _Store:
            def download(self, key, local_path):
                downloads.append(key)
                return True

        assert (
            delivery._get_recipients(
                self._Cfg(), _Store(), tmp_path, ["not-an-address"]
            )
            == []
        )
        assert downloads == []

    def test_the_override_reaches_the_send_phase_and_archives_as_a_test(
        self, monkeypatch, tmp_path
    ):
        from app.domain.crawl import CrawlReport
        from app.domain.post import Post

        seen: dict = {}
        post = Post(title="t", link="https://x.example/p", published_date="2026-10-09")
        monkeypatch.setattr(main.Config, "load", classmethod(lambda cls: self._Cfg()))
        monkeypatch.setattr(main, "_setup_aws_env", lambda *a: None)
        monkeypatch.setattr(main, "log_run_summary", lambda *a, **k: None)
        monkeypatch.setattr(
            main,
            "fetch_and_filter_posts",
            lambda *a, **k: ([post], "2026-10-10", [], CrawlReport()),
        )

        def build(*a, **k):
            seen["archive_suffix"] = k["archive_suffix"]
            return tmp_path / "n.html"

        def send(_path, _date, _cfg, _store, _mailer, _language, _root, recipients):
            seen["recipients"] = recipients
            return DeliveryOutcome(resolved=1, attempted=1, succeeded=1)

        monkeypatch.setattr(main, "process_posts_and_create_newsletter", build)
        monkeypatch.setattr(main, "process_newsletter_emails", send)
        result = main.handler({"RECIPIENTS": "me@example.com"}, None)
        assert result["statusCode"] == 200
        assert seen == {"archive_suffix": "tests", "recipients": ["me@example.com"]}


class TestArchiveKeys:
    """Only the run that delivers an issue may write its canonical archive key:
    the bucket keeps no versions, and a rebuild can carry different posts."""

    _Cfg = TestRecipientsOverrideInTheContainer._Cfg

    def _suffix(self, monkeypatch, delivered, recipients=None, attempt=None):
        monkeypatch.setattr(delivery, "_already_delivered", lambda *a: set(delivered))
        if attempt:
            monkeypatch.setenv("AWS_BATCH_JOB_ATTEMPT", attempt)
        else:
            monkeypatch.delenv("AWS_BATCH_JOB_ATTEMPT", raising=False)
        return delivery.archive_suffix(
            self._Cfg(), object(), "2026-10-10", Language.KO, recipients
        )

    def test_the_scheduled_first_attempt_writes_the_canonical_key(self, monkeypatch):
        assert self._suffix(monkeypatch, delivered=[]) == ""

    def test_a_test_send_archives_under_tests(self, monkeypatch):
        assert self._suffix(
            monkeypatch, delivered=["a@x.com"], recipients="me@x.com"
        ) == ("tests")

    def test_a_retry_after_sending_does_not_replace_the_delivered_copy(
        self, monkeypatch
    ):
        assert self._suffix(monkeypatch, delivered=["a@x.com"], attempt="2") == (
            "retries/2"
        )

    def test_a_retry_outside_batch_is_keyed_by_the_utc_clock(self, monkeypatch):
        # A local rerun has no AWS_BATCH_JOB_ATTEMPT; the wall clock
        # still keeps each rebuild apart from the delivered copy.
        from datetime import UTC, datetime

        class _Frozen(datetime):
            @classmethod
            def now(cls, tz=None):
                assert tz is UTC
                return datetime(2026, 10, 10, 9, 30, 5, tzinfo=UTC)

        monkeypatch.setattr(delivery, "datetime", _Frozen)
        assert self._suffix(monkeypatch, delivered=["a@x.com"]) == (
            "retries/20261010T093005"
        )

    @pytest.mark.parametrize(
        ("suffix", "expected"),
        [
            ("", ["newsletters", "articles"]),
            ("tests", ["newsletters/tests", "articles/tests"]),
        ],
    )
    def test_uploads_use_the_suffix(self, monkeypatch, tmp_path, suffix, expected):
        prefixes = []
        newsletter = tmp_path / "n.html"
        article = tmp_path / "articles" / "a.html"
        monkeypatch.setattr(pipeline, "_prepare_and_save_posts", lambda *a: tmp_path)
        monkeypatch.setattr(pipeline, "_generate_greeting", lambda *a: "hi")
        monkeypatch.setattr(
            pipeline, "_build_newsletter", lambda *a: (newsletter, [article.name])
        )
        monkeypatch.setattr(
            pipeline,
            "_upload_files",
            lambda _paths, prefix, *a: prefixes.append(prefix),
        )
        pipeline.process_posts_and_create_newsletter(
            [],
            "2026-10-10",
            self._Cfg(),
            None,
            None,
            None,
            tmp_path,
            archive_suffix=suffix,
        )
        assert prefixes == expected


class TestModelFailureAlert:
    class _Publisher:
        def __init__(self):
            self.published: list[dict] = []

        def publish(self, subject, message):
            self.published.append({"Subject": subject, "Message": message})

    class _SNS:
        def __init__(self):
            self.published: list[dict] = []

        def publish(self, **kwargs):
            self.published.append(kwargs)

    class _Session:
        def __init__(self, sns):
            self.sns = sns

        def client(self, name):
            return self.sns

    def _post(self, title):
        from app.domain.post import Post

        return Post(
            title=title, link=f"https://x.example/{title}", published_date="2026-10-09"
        )

    def test_a_shipped_issue_with_failed_calls_alerts(self):
        publisher = self._Publisher()
        alerts.maybe_send_model_failure_alert(
            publisher,
            "tech-digest",
            [self._post("kept")],
            [
                (self._post("lost"), "Summarization failed (no model response)."),
                (self._post("low"), "Off topic."),
            ],
        )
        [message] = publisher.published
        assert "Model Failures" in message["Subject"]
        assert "lost" in message["Message"] and "low" not in message["Message"]

    def test_verdicts_alone_do_not_alert(self):
        publisher = self._Publisher()
        alerts.maybe_send_model_failure_alert(
            publisher,
            "tech-digest",
            [self._post("kept")],
            [(self._post("low"), "Off topic.")],
        )
        assert publisher.published == []


class TestChromeLanguage:
    @pytest.mark.parametrize(
        ("value", "language", "expected"),
        [
            ("Thanks", Language.KO, "Thanks"),
            (
                {Language.KO: "감사합니다", Language.EN: "Thanks"},
                Language.KO,
                "감사합니다",
            ),
            ({Language.EN: "Thanks"}, Language.KO, None),
            (None, Language.EN, None),
        ],
    )
    def test_a_footer_may_be_set_once_or_per_language(self, value, language, expected):
        from app.application.pipeline import _for_language

        assert _for_language(value, language) == expected


class TestHandlerWiring:
    def test_the_summarizer_gets_the_real_image_probe(self, monkeypatch):
        # No fixture post carries an image, so a probe that dropped every image
        # would pass the golden snapshot; pin the wiring instead.
        from app.adapters.http import probe_email_image
        from app.domain.crawl import CrawlReport

        seen = {}

        def _fetch(config, source, models, image_probe, **kwargs):
            seen["probe"] = image_probe
            return [], "2026-10-10", [], CrawlReport()

        class _Cfg:
            class resources:
                project_name = "tech-digest"
                profile_name = None
                default_region_name = "ap-northeast-2"
                bedrock_region_name = "us-west-2"
                s3_bucket_name = "bucket"

        monkeypatch.setattr(main.Config, "load", classmethod(lambda cls: _Cfg()))
        monkeypatch.setattr(main, "_boto_sessions", lambda _cfg: (None, None))
        monkeypatch.setattr(main, "_setup_aws_env", lambda *a: None)
        monkeypatch.setattr(main, "log_run_summary", lambda *a, **k: None)
        monkeypatch.setattr(main, "fetch_and_filter_posts", _fetch)
        assert main.handler({}, None)["statusCode"] == 200
        assert seen["probe"] is probe_email_image


class TestModelFailureAlertFromTheHandler:
    def test_a_shipped_issue_that_lost_a_post_pages(self, monkeypatch, tmp_path):
        from app.domain.crawl import CrawlReport
        from app.domain.post import Post

        sns = TestModelFailureAlert._SNS()
        session = TestModelFailureAlert._Session(sns)

        class _Cfg:
            class resources:
                project_name = "tech-digest"
                profile_name = None
                default_region_name = "ap-northeast-2"
                bedrock_region_name = "us-west-2"
                # Read when the handler builds the store for archiving.
                s3_bucket_name = "bucket"

            class scraping:
                expected_flaky_urls = ()

            class newsletter:
                send_emails = False

        kept = Post(
            title="kept", link="https://x.example/k", published_date="2026-10-09"
        )
        lost = Post(
            title="lost", link="https://x.example/l", published_date="2026-10-09"
        )
        newsletter = tmp_path / "n.html"
        newsletter.write_text("<html></html>", encoding="utf-8")
        monkeypatch.setattr(main, "is_running_in_aws", lambda: True)
        monkeypatch.setenv(main.EnvVars.TOPIC_ARN.value, "arn:topic")
        monkeypatch.setattr(main, "_boto_sessions", lambda _cfg: (session, session))
        monkeypatch.setattr(main.Config, "load", classmethod(lambda cls: _Cfg()))
        monkeypatch.setattr(main, "_setup_aws_env", lambda *a: None)
        monkeypatch.setattr(main, "log_run_summary", lambda *a, **k: None)
        monkeypatch.setattr(main, "archive_suffix", lambda *a: "")
        monkeypatch.setattr(
            main,
            "fetch_and_filter_posts",
            lambda *a, **k: (
                [kept],
                "2026-10-10",
                [(lost, "Summarization failed (no model response).")],
                CrawlReport(),
            ),
        )
        monkeypatch.setattr(
            main, "process_posts_and_create_newsletter", lambda *a, **k: newsletter
        )
        assert main.handler({}, None)["statusCode"] == 200
        assert [m["Subject"] for m in sns.published] == [
            "[tech-digest] Model Failures — WARN"
        ]


class TestMarkdownFailureStillSanitizes:
    """The summary is rendered with ``| safe``. When markdown conversion raises,
    the fallback must still escape and sanitize, never pass model text through."""

    def test_script_and_event_handlers_do_not_survive(self, monkeypatch):
        from app.domain import summary

        def _broken(*args, **kwargs):
            raise RuntimeError("markdown extension crashed")

        monkeypatch.setattr(summary.markdown, "markdown", _broken)
        output = summary.SummaryOutput(
            summary='<script>alert(1)</script><img src=x onerror="alert(2)">'
        )
        html = output.summary.lower()
        assert "<script" not in html
        assert "<img" not in html
        # Escaped text may still spell the attribute name; it must not be markup.
        assert not re.search(r"<[^>]*onerror", html)


class TestEntryPointsLogUnderTheAppLogger:
    """`python -m app.main` names the module "__main__": a logger made from
    __name__ there is not a child of the configured "app" logger, and every INFO
    line it writes (RUN_STARTED, which the missing-run alarm counts, included)
    is dropped. The unit tests import the module as app.main, so they would not
    see it."""

    @pytest.mark.parametrize(
        "path",
        [
            p
            for p in (Path(__file__).resolve().parent.parent / "app").rglob("*.py")
            if 'if __name__ == "__main__"' in p.read_text(encoding="utf-8")
        ],
        ids=lambda p: p.name,
    )
    def test_a_runnable_module_names_its_logger(self, path):
        source = path.read_text(encoding="utf-8")
        assert "getLogger(__name__)" not in source
        module = ".".join(path.relative_to(path.parents[1]).with_suffix("").parts)
        assert f'logging.getLogger("{module}")' in source

    def test_the_named_logger_reaches_the_app_handlers(self):
        import app.main

        assert app.main.logger.parent is logging.getLogger("app")
