"""The selector: the content gate, the reading of the filter's answers, the reasons the
run report and the alerts use. The line-up rules are in test_summary, the editorial
ranking in test_editorial_ranking."""

from __future__ import annotations

import pytest

from app.domain.summary import MODEL_FAILURE_PREFIXES
from tests.fakes import Chain, make_post, selector


class TestFilterPosts:
    def test_inputs_match_the_prompt_variables(self):
        # The chain is faked everywhere else, so a key the prompt requires but
        # _filter_posts stops sending would KeyError on every real call while CI
        # stays green.
        from app.application.prompts.prompts import FilteringPrompt

        seen: list[dict] = []

        class _Recording:
            def batch(self, inputs, config=None, return_exceptions=False):
                seen.extend(inputs)
                return [{"score": "0.70", "reason": "ok"} for _ in inputs]

            def invoke(self, single):
                raise AssertionError("batch path expected")

        s = selector()
        s.filter = _Recording()
        s.qualify([make_post("a")])
        assert set(seen[0]) == set(FilteringPrompt.input_variables)
        assert seen[0]["source_url"].startswith("https://")

    def test_score_boundary_inclusive(self):
        s = selector(min_score=0.70)
        posts = [make_post("a"), make_post("b")]
        s.filter = Chain(
            [
                {"score": "0.70", "reason": "ok"},  # == min: kept
                {"score": "0.69", "reason": "low"},  # < min: dropped
            ]
        )
        kept, dropped = s.qualify(posts)
        assert [p.title for p in kept] == ["a"]
        assert len(dropped) == 1

    @pytest.mark.parametrize("response", [{}, {"reason": "declined"}, {"score": " "}])
    def test_a_response_without_a_score_is_a_failure_not_a_zero(self, response):
        # A refusal or a truncated answer parses to no score. Defaulting it to 0.0
        # filed it under "low relevance", so a model declining every post read
        # as a quiet week instead of a failure.
        s = selector(min_score=0.7)
        s.filter = Chain([response])
        kept, dropped = s.qualify([make_post("a")])
        assert kept == []
        [(_post_a, reason)] = dropped
        assert reason.startswith("Filtering failed")

    @pytest.mark.parametrize("raw", ["8.5", "-0.3", "1.05"])
    def test_out_of_range_score_is_a_failed_call(self, raw):
        # A dropped decimal point ('8.5' for 0.85) used to be clamped to 1.0,
        # which passed min_score and ranked it first — evicting better posts.
        s = selector(min_score=0.0)
        s.filter = Chain([{"score": raw, "reason": "x"}])
        kept, dropped = s.qualify([make_post("a")])
        assert kept == []
        [(_, reason)] = dropped
        assert reason.startswith("Filtering failed")

    def test_the_feed_title_is_kept(self):
        # The filter judges; it does not retitle. Model titles varied in casing
        # between runs and mangled "<T>"-style text.
        s = selector(min_score=0.5)
        posts = [make_post("Using <T> Generics in Practice")]
        s.filter = Chain([{"score": "0.9", "reason": "x"}])
        [kept], _ = s.qualify(posts)
        assert kept.title == "Using <T> Generics in Practice"

    def test_non_numeric_score_does_not_crash_and_is_recorded(self):
        s = selector(min_score=0.5)
        posts = [make_post("a")]
        s.filter = Chain([{"score": "not-a-number", "reason": "x"}])
        kept, dropped = s.qualify(posts)
        # Parse error is logged; the post is not included BUT is accounted for
        # in filtered_out_posts (not silently lost from the run report).
        assert kept == []
        assert len(dropped) == 1
        assert "unparseable" in dropped[0][1].lower()

    def test_none_response_aligned_and_recorded(self):
        # Simulates the sequential-fallback path returning None for a failed
        # item — must not misalign or crash, and the post is recorded.
        s = selector(min_score=0.5)
        posts = [make_post("a"), make_post("b")]
        s.filter = Chain([None, {"score": "0.9", "reason": "ok"}])
        kept, dropped = s.qualify(posts)
        assert [p.title for p in kept] == ["b"]
        assert any("failed" in r.lower() for _, r in dropped)


class TestFilterProductLabel:
    @pytest.mark.parametrize(
        ("raw", "stored"),
        [
            (" Amazon Bedrock AgentCore ", "Amazon Bedrock AgentCore"),
            ("None", ""),
            ("N/A", ""),
            ("-", ""),
        ],
    )
    def test_the_filter_product_is_stored_on_the_post(self, raw, stored):
        s = selector(min_score=0.5)
        s.filter = Chain([{"score": "0.95", "reason": "r", "product": raw}])
        [kept], _ = s.qualify([make_post("a")])
        assert kept.product == stored


class TestFilterInputIsProseNotMarkup:
    """Filtering is ~74% of this pipeline's Bedrock cost and its input was raw
    HTML, of which ~87% was markup on a real run (77,417 chars of HTML around
    5,669 chars of article). The rubric scores topic and quality, which live in
    the prose, so the markup was pure spend."""

    def test_markup_stripped_from_filter_input(self):
        s = selector([{"score": "0.90", "reason": ""}])
        html = (
            '<div class="nav"><script>var a=1;</script>'
            "<style>.x{color:red}</style><p>Real article prose here.</p></div>"
        )
        s.qualify([make_post("a", content=html)])
        sent = s.filter.inputs[0]["post"]
        assert "Real article prose here." in sent
        assert "<script>" not in sent and "class=" not in sent
        assert len(sent) < len(html)


class TestImpactTieBreak:
    """The rubric's anchors tie often; the filter's impact decides among equal
    scores before recency does."""

    @pytest.mark.parametrize(
        ("raw", "stored"),
        [
            ("3", 3),
            (" 2 ", 2),
            ("3.", 3),
            ("2 (a good share)", 2),
            ("5", 0),
            ("12", 0),
            ("high", 0),
            (None, 0),
        ],
    )
    def test_an_unreadable_impact_ranks_last_instead_of_failing(self, raw, stored):
        s = selector(min_score=0.5)
        s.filter = Chain([{"score": "0.95", "reason": "r", "impact": raw}])
        [kept], _ = s.qualify([make_post("a")])
        assert kept.impact == stored


class TestFailureReasonsAreRecognisable:
    """main's "Model Failures" alert matches reasons by prefix. Every failure path
    here must produce one, and a verdict must not — or a reworded message
    silences the alert, or every quiet week pages someone."""

    @staticmethod
    def _reasons_after_filter(response) -> list[str]:
        s = selector(min_score=0.7)
        s.filter = Chain([response])
        _, dropped = s.qualify([make_post("a")])
        return [reason for _, reason in dropped]

    @pytest.mark.parametrize(
        "response",
        [
            None,  # the call failed
            {"reason": "x"},  # no score
            {"score": "8.5", "reason": "x"},  # out of range
            {"score": "high", "reason": "x"},  # unparseable
        ],
    )
    def test_filter_failures(self, response):
        [reason] = self._reasons_after_filter(response)
        assert reason.startswith(MODEL_FAILURE_PREFIXES), reason

    @pytest.mark.parametrize("response", [{"score": "0.2", "reason": "Off topic."}])
    def test_a_low_score_verdict_is_not_a_failure(self, response):
        [reason] = self._reasons_after_filter(response)
        assert not reason.startswith(MODEL_FAILURE_PREFIXES)

    def test_a_thin_post_is_not_a_failure(self):
        s = selector(min_content_length=600)
        _, dropped = s.qualify([make_post("thin", content="<p>short</p>")])
        [(_, reason)] = dropped
        assert not reason.startswith(MODEL_FAILURE_PREFIXES)
