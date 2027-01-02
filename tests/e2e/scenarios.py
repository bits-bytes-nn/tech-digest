"""What must hold for readers and the operator, checked on the real entry point.

Each scenario starts ``app.main`` in its own process against ``World`` and looks only at
what leaves it: mails, stored objects, alerts, the log and the exit code. Plain functions
with asserts, so pytest runs them locally and ``python scenarios.py`` runs them inside the
container image (see the Docker job in ci.yml).
"""

from __future__ import annotations

import base64
import email
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from world import BUCKET, MODELS, PREFIX, Article, World  # noqa: E402

DATE = "2026-10-31"
READERS = ["one@example.com", "two@example.com"]
LEDGER = f"{PREFIX}/deliveries/delivered-dev-{DATE}-ko.json"
ARCHIVE = f"{PREFIX}/newsletters/newsletter-dev-{DATE}-ko.html"


def _articles() -> list[Article]:
    return [
        Article("alpha", "Alpha Launch", 0.95, "2026-10-28T09:00:00+00:00"),
        Article("beta", "Beta Launch", 0.90, "2026-10-27T09:00:00+00:00"),
        Article("gamma", "Gamma Guide", 0.85, "2026-10-26T09:00:00+00:00"),
        Article("delta", "Delta Guide", 0.75, "2026-10-25T09:00:00+00:00"),
        Article("noise", "Company Picnic", 0.05, "2026-10-29T09:00:00+00:00"),
        Article("late", "Next Week", 0.95, "2026-10-31T09:00:00+00:00"),
        Article("early", "Last Week", 0.95, "2026-10-20T09:00:00+00:00"),
    ]


def _run(
    world: World, *args: str, feeds: tuple[str, ...] = ("/feed",)
) -> tuple[int, str]:
    config = {
        "resources": {
            "project_name": "tech-digest",
            "stage": "dev",
            "default_region_name": "ap-northeast-2",
            "bedrock_region_name": "us-west-2",
            "s3_bucket_name": BUCKET,
            "s3_prefix": PREFIX,
        },
        "scraping": {"rss_urls": [world.url + f for f in feeds]},
        "summarization": {
            "filtering_criteria": "amazon",
            "filtering_model_id": MODELS[0],
            "summarization_model_id": MODELS[1],
            "greeting_model_id": MODELS[2],
            "min_score": 0.7,
            "max_posts": 3,
            "review_summaries": True,
        },
        "newsletter": {"sender": "digest@example.com", "send_emails": True},
    }
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "config.yaml"
        path.write_text(json.dumps(config), encoding="utf-8")  # JSON is YAML
        env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")} | {
            "E2E_CONFIG": str(path),
            "E2E_ROOT": root,
            "PYTHONPATH": os.environ.get("E2E_APP_ROOT", str(HERE.parent.parent)),
            "AWS_ENDPOINT_URL": world.url,
            "AWS_ACCESS_KEY_ID": "test",
            "AWS_SECRET_ACCESS_KEY": "test",
            "AWS_BATCH_JOB_ID": "e2e",
            "AWS_REQUEST_CHECKSUM_CALCULATION": "when_required",
            "TOPIC_ARN": "arn:aws:sns:ap-northeast-2:123456789012:alerts",
            "LOG_TO_FILE": "false",
        }
        done = subprocess.run(
            [sys.executable, str(HERE / "launch.py"), "--end-date", DATE, *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
    log = done.stdout + done.stderr
    assert not world.unexpected, (world.unexpected, log[-3000:])
    return done.returncode, log


def _parts(raw: str) -> tuple[Message, dict[str, str]]:
    message = email.message_from_bytes(base64.b64decode(raw))
    bodies = {
        p.get_content_type(): p.get_payload(decode=True).decode()
        for p in message.walk()
        if not p.is_multipart()
    }
    return message, bodies


def _alert_names(world: World) -> list[str]:
    return [subject for subject, _ in world.alerts]


def the_issue_reaches_every_reader() -> None:
    with World(_articles(), READERS) as world:
        code, log = _run(world)
    assert code == 0, log[-3000:]
    assert [to for to, _ in world.mails] == READERS
    message, bodies = _parts(world.mails[0][1])
    assert message["To"] == READERS[0], "readers must not see each other"
    html, text = bodies["text/html"], bodies["text/plain"]
    # The three best posts of the window in order; the off-topic one and the other weeks' not.
    assert (
        html.index("Alpha Launch")
        < html.index("Beta Launch")
        < html.index("Gamma Guide")
    )
    assert not any(
        t in html for t in ("Delta Guide", "Company Picnic", "Next Week", "Last Week")
    )
    assert html.count("<figcaption>") == 3 and "/img/alpha.png" in html
    assert "run --alpha" in html and "run --alpha" in text
    assert world.objects[ARCHIVE].decode() == html, "the archive is what readers got"
    assert json.loads(world.objects[LEDGER])["delivered"] == READERS
    assert "RUN_STARTED" in log and not world.alerts, world.alerts


def a_dead_source_costs_its_posts_and_not_the_issue() -> None:
    with World(_articles(), READERS, broken_feeds={"/dead"}) as world:
        code, log = _run(world, feeds=("/feed", "/dead"))
    assert code == 0 and len(world.mails) == 2, log[-3000:]
    assert _alert_names(world) == ["[tech-digest] Crawl Health — ALERT"]
    assert "/dead" in world.alerts[0][1]


def a_failed_summary_is_replaced_by_the_next_post() -> None:
    with World(_articles(), READERS, failing_summaries={"alpha"}) as world:
        code, log = _run(world)
    assert code == 0 and len(world.mails) == 2, log[-3000:]
    html = _parts(world.mails[0][1])[1]["text/html"]
    assert "Alpha Launch" not in html and "Delta Guide" in html
    assert _alert_names(world) == ["[tech-digest] Model Failures — WARN"]


def a_rerun_sends_the_same_issue_to_the_readers_still_owed() -> None:
    readers = [*READERS, "three@example.com", "four@example.com"]
    with World(_articles(), readers, rejected={READERS[1]}) as world:
        code, log = _run(world)
        assert code == 0, log[-3000:]
        assert [to for to, _ in world.mails] == [readers[0], *readers[2:]]
        assert _alert_names(world) == ["[tech-digest] Newsletter Delivery — ALERT"]
        delivered = world.objects[ARCHIVE]
        world.rejected.clear()
        world.failing_summaries.add("alpha")  # a rebuild would differ
        world.model_calls = 0
        for _ in range(2):  # the second rerun has nobody left
            code, log = _run(world)
            assert code == 0, log[-3000:]
    assert sorted(to for to, _ in world.mails) == sorted(readers), "each reader once"
    assert world.model_calls == 0, "the issue was already paid for"
    assert world.objects[ARCHIVE] == delivered
    bodies = {_parts(raw)[1]["text/html"] for _, raw in world.mails}
    assert bodies == {delivered.decode()}, "every reader gets the same issue"


def two_runs_at_once_do_not_mail_the_list_twice() -> None:
    readers = [f"reader{i}@example.com" for i in range(6)]
    with World(_articles(), readers) as world, ThreadPoolExecutor(2) as pool:
        codes = sorted(code for code, _ in pool.map(lambda _: _run(world), range(2)))
    sent = [to for to, _ in world.mails]
    assert set(sent) == set(readers)
    if codes == [0, 0]:  # the second run started after the first had finished
        assert len(sent) == len(readers)
    else:
        # The run that loses the ledger stops; a mail it had in flight may repeat once.
        assert codes == [0, 1] and len(sent) <= len(readers) + 1, (codes, sent)
        failed = "[tech-digest] Newsletter Delivery — FAILED"
        assert _alert_names(world) == [failed]
    bodies = {_parts(raw)[1]["text/html"] for _, raw in world.mails}
    assert bodies == {world.objects[ARCHIVE].decode()}, "one issue, the stored one"


def a_broken_line_in_the_list_is_reported() -> None:
    with World(_articles(), [READERS[0], "two@example", READERS[1]]) as world:
        code, log = _run(world)
    assert code == 0 and [to for to, _ in world.mails] == READERS, log[-3000:]
    assert _alert_names(world) == ["[tech-digest] Newsletter Delivery — ALERT"]
    assert "1 in the recipients file" in world.alerts[0][1]


def an_issue_that_s3_refuses_goes_out_and_is_reported() -> None:
    with World(_articles(), READERS, denied_keys={ARCHIVE}) as world:
        code, log = _run(world)
    assert code == 0 and [to for to, _ in world.mails] == READERS, log[-3000:]
    assert _alert_names(world) == ["[tech-digest] Newsletter Archive — ALERT"]


def a_week_without_posts_is_reported() -> None:
    with World(_articles(), READERS) as world:
        code, log = _run(world, feeds=("/quiet",))
    assert code == 0 and not world.mails, log[-3000:]
    assert _alert_names(world) == ["[tech-digest] Empty Digest — ALERT"]


def a_test_send_leaves_no_trace_on_the_issue() -> None:
    archive = ARCHIVE.replace("newsletters/", "newsletters/tests/")
    with World(_articles(), READERS, denied_keys={archive}) as world:
        code, log = _run(world, "--recipients", "me@example.com")
    assert code == 0, log[-3000:]
    assert [to for to, _ in world.mails] == ["me@example.com"]
    assert LEDGER not in world.objects and ARCHIVE not in world.objects
    assert "RUN_STARTED" not in log
    assert not world.alerts, "nothing about the issue went wrong"


# The mail at two widths, as frames of one page, with what the browser laid out. Frames,
# because a headless window cannot be as narrow as a phone.
MEASURE = """<body><script>
const mail = %s;
Promise.all([375, 1000].map(width => new Promise(done => {
  const frame = document.createElement("iframe");
  frame.style.cssText = `width:${width}px;height:900px;border:0`;
  frame.srcdoc = mail;
  frame.onload = () => {
    const page = frame.contentDocument;
    done({
      width,
      content: page.documentElement.scrollWidth,
      button: page.querySelector("td.cta-button a").getBoundingClientRect().height,
    });
  };
  document.body.append(frame);
}))).then(sizes => document.body.innerText = "SIZES" + JSON.stringify(sizes) + "END");
</script></body>"""


def the_mail_fits_a_phone_and_a_desktop() -> None:
    names = ("google-chrome-stable", "google-chrome", "chromium")
    mac = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    chrome = next(filter(shutil.which, (*names, mac)), None)
    if chrome is None:
        raise unittest.SkipTest("no Chrome")
    with World(_articles(), READERS) as world:
        code, log = _run(world)
        assert code == 0, log[-3000:]
        html = _parts(world.mails[0][1])[1]["text/html"]
        with tempfile.TemporaryDirectory() as root:
            page = Path(root) / "page.html"
            mail = json.dumps(html).replace("</", "<\\/")
            page.write_text(MEASURE % mail, encoding="utf-8")
            dom = subprocess.run(
                [
                    *(chrome, "--headless=new", "--no-sandbox"),
                    *("--disable-dev-shm-usage", f"--user-data-dir={root}/profile"),
                    *("--virtual-time-budget=10000", "--dump-dom", page.as_uri()),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            ).stdout
    found = re.search(r"SIZES(.*?)END", dom)
    assert found, dom[-2000:]
    for size in json.loads(found[1]):
        assert size["content"] <= size["width"], f"scrolls sideways: {size}"
        assert size["button"] >= 40, f"too small to tap: {size}"


SCENARIOS = (
    the_issue_reaches_every_reader,
    a_dead_source_costs_its_posts_and_not_the_issue,
    a_failed_summary_is_replaced_by_the_next_post,
    a_rerun_sends_the_same_issue_to_the_readers_still_owed,
    two_runs_at_once_do_not_mail_the_list_twice,
    a_broken_line_in_the_list_is_reported,
    an_issue_that_s3_refuses_goes_out_and_is_reported,
    a_week_without_posts_is_reported,
    a_test_send_leaves_no_trace_on_the_issue,
    the_mail_fits_a_phone_and_a_desktop,
)

if __name__ == "__main__":
    for scenario in SCENARIOS:
        scenario()
        print(f"ok  {scenario.__name__}")
