"""The editorial ranking: one listwise call orders the posts tied at the cut.

The model's judgment is not asserted. What is pinned: when the call runs, what
it may change (order among qualifying posts, never the score order, the caps or
the slot count) and that no failure of it can lose the issue."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.application.editorial import EditorialRanker, parse_ranking
from app.application.prompts.prompts import EditorialRankingPrompt
from app.application.summarize import Summarizer, SummarizerSettings
from app.domain.constants import LanguageModelId
from app.domain.post import Post, relevance_key
from app.domain.summary import editorial_candidates, select_for_digest

NOW = datetime(2026, 12, 12, tzinfo=UTC)


def _post(title: str, score: float = 0.95, impact: int = 2, age: int = 0) -> Post:
    post = Post(
        title=title,
        link=f"https://example.com/{title}",
        published_date=NOW - timedelta(days=age),
    )
    post.score, post.impact, post.product = score, impact, title
    return post


class _Models:
    """A ChatModelProvider whose model answers with ``reply`` (or raises it)."""

    def __init__(self, reply):
        self.reply = reply
        self.calls: list[str] = []

    def get_model(self, **_kwargs):
        def answer(prompt):
            self.calls.append(prompt.to_string())
            if isinstance(self.reply, Exception):
                raise self.reply
            return AIMessage(content=self.reply)

        return RunnableLambda(answer)


class TestWhenARankingIsNeeded:
    @staticmethod
    def _titles(posts, lineup):
        tied, slots = editorial_candidates(posts, lineup)
        return {p.title for p in tied}, slots

    def test_no_tie_at_the_cut_needs_none(self):
        posts = [_post("a", 0.95), _post("b", 0.95), _post("c", 0.90)]
        assert self._titles(posts, select_for_digest(posts, 2, None)) == (set(), 0)

    def test_a_tie_straddling_the_cut_returns_the_tied_group(self):
        posts = [_post(t, 0.95) for t in "abcd"] + [_post("low", 0.90)]
        assert self._titles(posts, select_for_digest(posts, 3, None)) == (
            set("abcd"),
            3,
        )

    def test_only_the_score_and_impact_group_at_the_cut_is_offered(self):
        # Impact already decides between the impact-3 posts and the rest.
        posts = [_post(t, impact=3) for t in "ab"] + [_post(t) for t in "cde"]
        assert self._titles(posts, select_for_digest(posts, 3, None)) == (set("cde"), 1)

    def test_impact_deciding_the_cut_needs_none(self):
        posts = [_post(t, impact=3) for t in "abc"] + [_post("d"), _post("e", impact=1)]
        assert self._titles(posts, select_for_digest(posts, 3, None)) == (set(), 0)

    def test_a_cap_that_pushed_the_cut_down_moves_the_contest(self):
        # b shares a's product, so the cap hands the second slot to a 0.90 post,
        # and d, tied with it, is then in contention.
        posts = [_post("a", 0.95), _post("b", 0.95), _post("c", 0.90), _post("d", 0.90)]
        posts[1].product = "a"
        lineup = select_for_digest(posts, 2, None, max_per_product=1)
        assert [p.title for p in lineup] == ["a", "c"]
        assert self._titles(posts, lineup) == ({"c", "d"}, 1)

    def test_fewer_posts_than_slots_needs_none(self):
        posts = [_post("a"), _post("b")]
        assert self._titles(posts, select_for_digest(posts, 3, None)) == (set(), 0)


class TestTheRankOrder:
    def test_the_ranking_breaks_ties_of_score_and_impact_only(self):
        ranked, newer, bigger, higher = (
            _post("ranked", age=5),
            _post("newer"),
            _post("bigger", impact=3, age=9),
            _post("higher", score=1.0, impact=1, age=9),
        )
        ranked.editorial_rank = 1
        order = sorted([ranked, newer, bigger, higher], key=relevance_key, reverse=True)
        assert [p.title for p in order] == ["higher", "bigger", "ranked", "newer"]


class TestParseRanking:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("2, 0, 1", [2, 0, 1]),
            ("2,2,0", [2, 0]),  # a repeat counts once
            ("1, 0,", [1, 0]),
            ("7, 1", []),  # an id that was never offered
            ("3 (impact 3), 0", []),  # numbers inside words are not ids
            ("id 1 then id 0", []),
            ("", []),
        ],
    )
    def test_only_a_plain_list_of_offered_ids_is_read(self, text, expected):
        assert parse_ranking(text, 3) == expected


class TestEditorialRanker:
    def test_the_model_order_becomes_the_rank(self):
        posts = [_post("a"), _post("b"), _post("c")]
        models = _Models("<ranking>2, 0</ranking>")
        assert EditorialRanker(models, LanguageModelId.GPT_6_1_SOL).rank(
            posts, ["launches"], 2
        )
        assert [p.editorial_rank for p in posts] == [1, 0, 2]
        # The call carries what the model needs to compare the posts.
        (prompt,) = models.calls
        assert '"title": "b"' in prompt and "launches" in prompt and " 2 " in prompt

    @pytest.mark.parametrize(
        "reply", [RuntimeError("throttled"), "no tag at all", "<ranking>9</ranking>"]
    )
    def test_any_failure_leaves_every_rank_at_zero(self, reply, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda _s: None)
        posts = [_post("a"), _post("b")]
        ranker = EditorialRanker(_Models(reply), LanguageModelId.GPT_6_1_SOL)
        assert not ranker.rank(posts, [], 1)
        assert [p.editorial_rank for p in posts] == [0, 0]


class TestTheLineUp:
    """Through the Summarizer: the ranking only reorders qualifying posts."""

    @staticmethod
    def _summarizer(ranker: EditorialRanker | None) -> Summarizer:
        s = Summarizer.__new__(Summarizer)
        s.settings = SummarizerSettings(
            filtering_model_id=LanguageModelId.GPT_6_1_SOL,
            summarization_model_id=LanguageModelId.CLAUDE_V5_5_SONNET,
            max_posts=2,
            max_per_product=1,
        )
        s.ranker = ranker
        s._summarize_posts = lambda posts: posts  # every summary succeeds
        return s

    def test_the_ranked_posts_take_the_slots_recency_would_have_given_away(self):
        posts = [_post("new"), _post("mid", age=1), _post("old", age=2)]
        posts.append(_post("low", score=0.90))
        models = _Models("<ranking>2, 1, 0</ranking>")
        s = self._summarizer(EditorialRanker(models, LanguageModelId.GPT_6_1_SOL))
        assert [p.title for p in s._summarize_lineup(posts)] == ["old", "mid"]
        # Only the tied posts were offered; the 0.90 one could not win a slot.
        assert "low" not in models.calls[0]

    def test_no_tie_means_no_call(self):
        posts = [_post("a"), _post("b"), _post("c", score=0.90)]
        models = _Models("<ranking>0</ranking>")
        s = self._summarizer(EditorialRanker(models, LanguageModelId.GPT_6_1_SOL))
        assert [p.title for p in s._summarize_lineup(posts)] == ["a", "b"]
        assert models.calls == []

    def test_a_failed_ranking_ships_the_unranked_line_up(self, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda _s: None)
        posts = [_post("new"), _post("mid", age=1), _post("old", age=2)]
        failing = EditorialRanker(
            _Models(RuntimeError("x")), LanguageModelId.GPT_6_1_SOL
        )
        assert [
            p.title for p in self._summarizer(failing)._summarize_lineup(posts)
        ] == [
            "new",
            "mid",
        ]


def test_the_real_prompt_formats():
    messages = EditorialRankingPrompt.get_prompt().format_messages(
        candidates="[]", included_topics="t", slots="3"
    )
    assert "<ranking>" in messages[-1].content
