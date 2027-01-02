"""From the collected posts to the written ones: only the line-up is paid for, a failed
summary gives its place away, and every post is either written or accounted for."""

from __future__ import annotations

from app.application.pipeline import MAX_BACKFILL_ROUNDS, select_and_write
from app.domain.post import Post
from tests.fakes import BODY, make_post, selector, writer


class _Drafts:
    """Drafts every post but those in ``failing``; ``calls`` is the order asked."""

    def __init__(self, failing: set[str] = frozenset()) -> None:  # type: ignore[assignment]
        self.failing = failing
        self.calls: list[str] = []

    def batch(self, inputs, **_):
        titles = [item["post"].split("|")[0] for item in inputs]
        self.calls.extend(titles)
        return [
            RuntimeError("down")
            if title in self.failing
            else {"summary": BODY, "tags": [], "urls": []}
            for title in titles
        ]


def _run(scores: list[float], failing: set[str] = frozenset(), **options):  # type: ignore[assignment]
    """Posts p0, p1, ... with these filter scores, through the real services."""
    posts = [make_post(f"p{i}", content=f"p{i}|본문") for i in range(len(scores))]
    s = selector([{"score": str(score), "reason": "r"} for score in scores], **options)
    w = writer()
    w.drafter = drafts = _Drafts(failing)  # type: ignore[assignment]
    written, dropped = select_and_write(posts, s, w)
    return _titles(written), {p.title: reason for p, reason in dropped}, drafts.calls


def _titles(posts: list[Post]) -> list[str]:
    return [p.title for p in posts]


def test_only_the_line_up_is_summarized():
    written, dropped, calls = _run([0.75, 0.9, 0.8], max_posts=2)
    assert written == calls == ["p1", "p2"]
    # Qualified but not chosen is no failure and no rejection.
    assert dropped == {}


def test_the_next_ranked_post_takes_a_failed_ones_place():
    written, dropped, calls = _run(
        [0.95, 0.9, 0.85, 0.8, 0.75], failing={"p0"}, max_posts=3
    )
    assert written == ["p1", "p2", "p3"]
    # Only the replacement was summarized in the second round.
    assert calls == ["p0", "p1", "p2", "p3"]
    assert dropped == {"p0": "Summarization failed (RuntimeError)."}


def test_backfill_is_bounded_when_every_summary_fails():
    names = {f"p{i}" for i in range(10)}
    written, dropped, calls = _run([0.9] * 10, failing=names, max_posts=2)
    assert written == []
    assert len(calls) == len(dropped) == 2 * (1 + MAX_BACKFILL_ROUNDS)


def test_an_issue_that_cannot_be_refilled_ships_short():
    written, dropped, _ = _run([0.9, 0.8, 0.2], failing={"p0"})
    assert written == ["p1"]
    assert set(dropped) == {"p0", "p2"}


def test_nothing_qualifies():
    assert _run([0.1, 0.2]) == ([], {"p0": "r", "p1": "r"}, [])


def test_text_already_in_the_summary_field_cannot_fake_success():
    post = make_post("p0", content="p0|본문")
    post.summary = "Feed teaser text that is not a real summary."
    w = writer()
    w.drafter = _Drafts(failing={"p0"})  # type: ignore[assignment]
    s = selector([{"score": "0.9", "reason": "r"}])
    assert select_and_write([post], s, w)[0] == []


def test_the_caps_of_the_config_reach_the_line_up():
    def titles(**caps) -> list[str]:
        posts = [make_post(f"p{i}", content=f"p{i}|본문") for i in range(3)]
        for post, source in zip(posts, ("aws", "aws", "meta"), strict=True):
            post.source = source
        answers = [
            {"score": score, "reason": "r", "product": product}
            for score, product in (("0.9", "EKS"), ("0.8", "EKS"), ("0.7", "Bedrock"))
        ]
        w = writer()
        w.drafter = _Drafts()  # type: ignore[assignment]
        return _titles(select_and_write(posts, selector(answers, **caps), w)[0])

    assert titles(max_posts=2) == ["p0", "p1"]
    assert titles(max_posts=2, max_per_source=1) == ["p0", "p2"]
    assert titles(max_posts=2, max_per_product=1) == ["p0", "p2"]


def test_the_editorial_ranking_decides_the_last_place():
    class _LastFirst:
        def rank(self, posts, _topics, _slots) -> bool:
            for place, post in enumerate(posts):
                post.editorial_rank = place + 1
            return True

    posts = [make_post(f"p{i}", content=f"p{i}|본문") for i in range(3)]
    s = selector([{"score": "0.9", "reason": "r"}] * 3, max_posts=1)
    unranked = s.refill(s.qualify(posts)[0])
    s.ranker = _LastFirst()  # type: ignore[assignment]
    w = writer()
    w.drafter = _Drafts()  # type: ignore[assignment]
    written, _ = select_and_write(posts, s, w)
    assert _titles(written) != _titles(unranked)
