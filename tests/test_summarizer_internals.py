"""Tests for Summarizer._filter_posts / _summarize_posts — the score parsing,
min_score boundary, title overwrite, None-response (post-fallback) alignment,
and malformed-output handling. Built via __new__ to avoid Bedrock setup."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from langchain_core.runnables import RunnableLambda

from app.application.summarize import Summarizer, SummarizerSettings
from app.domain.constants import Language, LanguageModelId
from app.domain.post import Post


def _post(title: str, content: str = "body", source: str = "unknown") -> Post:
    return Post(
        title=title,
        link=f"https://example.com/{title}",
        published_date=datetime.now(UTC),
        content=content,
        source=source,  # type: ignore[arg-type]
    )


# A summary long enough to clear the usable-summary floor, so tests about tags,
# images and alignment are not tripped by it (that floor has its own tests).
BODY = "<p>" + "모델이 실제로 받은 본문을 바탕으로 요약한 문장입니다. " * 60 + "</p>"


class _FakeChain:
    """Stands in for the filter/summarizer LangChain runnable: .batch returns
    the queued responses (aligned to inputs)."""

    def __init__(self, responses):
        self._responses = responses

    def batch(self, inputs, config=None, return_exceptions=False):
        return self._responses

    def invoke(self, single):  # used only if batch fails; not exercised here
        raise AssertionError("invoke should not be called in these tests")


def _settings(**overrides) -> SummarizerSettings:
    base = {
        "filtering_model_id": LanguageModelId.CLAUDE_V5_SONNET,
        "summarization_model_id": LanguageModelId.CLAUDE_V5_SONNET,
        "min_score": 0.7,
        "min_content_length": 0,
    }
    return SummarizerSettings.model_validate(base | overrides)


def _unexpected_shortening(_inputs):
    raise AssertionError("summary shortening was not expected in this test")


def _summarizer(min_score=0.7, **overrides):
    s = Summarizer.__new__(Summarizer)
    s.settings = _settings(min_score=min_score, **overrides)
    s.language = s.settings.language
    s.filtered_out_posts = []
    # Every image loads; tests about the mail-client check pass their own probe.
    s.image_probe = lambda url: 0
    # A test that reaches the shortener without meaning to should fail loudly,
    # not be absorbed by _fit_length's keep-the-original fallback.
    s.shortener = RunnableLambda(_unexpected_shortening)
    from app.application.llm_batching import BatchProcessor

    s.batch_processor = BatchProcessor(max_concurrency=2, batch_size=10)
    return s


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

        s = _summarizer()
        s.filter = _Recording()
        s._filter_posts([_post("a")])
        assert set(seen[0]) == set(FilteringPrompt.input_variables)
        assert seen[0]["source_url"].startswith("https://")

    def test_score_boundary_inclusive(self):
        s = _summarizer(min_score=0.70)
        posts = [_post("a"), _post("b")]
        s.filter = _FakeChain(
            [
                {"score": "0.70", "reason": "ok"},  # == min: kept
                {"score": "0.69", "reason": "low"},  # < min: dropped
            ]
        )
        kept = s._filter_posts(posts)
        assert [p.title for p in kept] == ["a"]
        assert len(s.filtered_out_posts) == 1

    @pytest.mark.parametrize("response", [{}, {"reason": "declined"}, {"score": " "}])
    def test_a_response_without_a_score_is_a_failure_not_a_zero(self, response):
        # A refusal or a truncated answer parses to no score. Defaulting it to 0.0
        # filed it under "low relevance", so a model declining every post read
        # as a quiet week instead of a failure.
        s = _summarizer(min_score=0.7)
        s.filter = _FakeChain([response])
        assert s._filter_posts([_post("a")]) == []
        [(_post_a, reason)] = s.filtered_out_posts
        assert reason.startswith("Filtering failed")

    @pytest.mark.parametrize("raw", ["8.5", "-0.3", "1.05"])
    def test_out_of_range_score_is_a_failed_call(self, raw):
        # A dropped decimal point ('8.5' for 0.85) used to be clamped to 1.0,
        # which passed min_score and ranked it first — evicting better posts.
        s = _summarizer(min_score=0.0)
        s.filter = _FakeChain([{"score": raw, "reason": "x"}])
        assert s._filter_posts([_post("a")]) == []
        [(_, reason)] = s.filtered_out_posts
        assert reason.startswith("Filtering failed")

    def test_filter_title_is_plain_text_not_escaped_markup(self):
        # decode_contents() returned "Q&amp;A"; autoescape then showed the
        # reader the entity. The filter's tags are all plain text.
        from app.application.llm_batching import HTMLTagOutputParser

        parser = HTMLTagOutputParser(
            tag_names=["score", "title"], text_tags=["score", "title"]
        )
        assert parser.parse("<score>0.8</score><title>Q&amp;A at AT&T</title>") == {
            "score": "0.8",
            "title": "Q&A at AT&T",
        }

    def test_the_feed_title_is_kept(self):
        # The filter judges; it does not retitle. Model titles varied in casing
        # between runs and mangled "<T>"-style text.
        s = _summarizer(min_score=0.5)
        posts = [_post("Using <T> Generics in Practice")]
        s.filter = _FakeChain([{"score": "0.9", "reason": "x"}])
        kept = s._filter_posts(posts)
        assert kept[0].title == "Using <T> Generics in Practice"

    def test_non_numeric_score_does_not_crash_and_is_recorded(self):
        s = _summarizer(min_score=0.5)
        posts = [_post("a")]
        s.filter = _FakeChain([{"score": "not-a-number", "reason": "x"}])
        kept = s._filter_posts(posts)
        # Parse error is logged; the post is not included BUT is accounted for
        # in filtered_out_posts (not silently lost from the run report).
        assert kept == []
        assert len(s.filtered_out_posts) == 1
        assert "unparseable" in s.filtered_out_posts[0][1].lower()

    def test_none_response_aligned_and_recorded(self):
        # Simulates the sequential-fallback path returning None for a failed
        # item — must not misalign or crash, and the post is recorded.
        s = _summarizer(min_score=0.5)
        posts = [_post("a"), _post("b")]
        s.filter = _FakeChain([None, {"score": "0.9", "reason": "ok"}])
        kept = s._filter_posts(posts)
        assert [p.title for p in kept] == ["b"]
        assert any("failed" in r.lower() for _, r in s.filtered_out_posts)

    def test_skips_posts_without_content(self):
        s = _summarizer(min_score=0.5)
        posts = [_post("a", content=""), _post("b", content="real")]
        s.filter = _FakeChain([{"score": "0.9", "reason": "ok"}])
        kept = s._filter_posts(posts)
        assert [p.title for p in kept] == ["b"]


class TestSummarizePosts:
    def test_summary_tags_urls_set(self):
        s = _summarizer()
        post = _post("a")
        s.summarizer = _FakeChain(
            [
                {
                    "summary": BODY + "Real summary content.",
                    "tags": "RAG, LLM",
                    "urls": [],
                }
            ]
        )
        assert s._summarize_posts([post]) == [post]
        assert "Real summary content." in post.summary
        # Tags preserve first-seen (relevance) order, not alphabetical.
        assert post.tags == ["RAG", "LLM"]

    def test_none_summary_aligned_no_crash(self):
        s = _summarizer()
        posts = [_post("a"), _post("b")]
        s.summarizer = _FakeChain(
            [None, {"summary": BODY + "Second.", "tags": [], "urls": []}]
        )
        assert s._summarize_posts(posts) == [posts[1]]
        assert posts[0].summary == ""  # failed item untouched
        assert "Second." in posts[1].summary

    def test_malformed_summary_logged_not_raised(self):
        s = _summarizer()
        post = _post("a")
        # Missing 'summary' key -> SummaryOutput validation fails -> logged.
        s.summarizer = _FakeChain([{"tags": "X", "urls": []}])
        assert s._summarize_posts([post]) == []
        assert post.summary == ""

    def test_one_liner_captured_and_flattened(self):
        s = _summarizer()
        post = _post("a")
        s.summarizer = _FakeChain(
            [
                {
                    "summary": BODY + "Body.",
                    "one_liner": "<b>Cuts latency</b>\n  by 40%.",
                    "tags": [],
                    "urls": [],
                }
            ]
        )
        s._summarize_posts([post])
        # Markup stripped (it is autoescaped at render time) and collapsed to one
        # line so it cannot break the single-line lede layout.
        assert post.one_liner == "Cuts latency by 40%."

    def test_hallucinated_image_dropped_real_one_kept(self):
        """An <img> the source article never contained renders as a broken image
        in the delivered mail, so it must not survive."""
        real = "https://cdn.example.com/real.png"
        s = _summarizer()
        post = _post("a", content=f'<p>text</p><img src="{real}">')
        post.images = [real]
        s.summarizer = _FakeChain(
            [
                {
                    "summary": (
                        BODY + f'<p>x</p><img src="{real}">'
                        '<img src="https://cdn.example.com/invented.png">'
                    ),
                    "tags": [],
                    "urls": [],
                }
            ]
        )
        s._summarize_posts([post])
        assert real in post.summary
        assert "invented.png" not in post.summary

    def test_a_dropped_image_takes_its_caption_with_it(self):
        s = _summarizer()
        post = _post("a", content="<p>text</p>")
        post.images = []
        s.summarizer = _FakeChain(
            [
                {
                    "summary": BODY
                    + '<figure><img src="https://cdn.example.com/invented.png">'
                    "<figcaption>아키텍처 다이어그램입니다.</figcaption></figure>",
                    "tags": [],
                    "urls": [],
                }
            ]
        )
        s._summarize_posts([post])
        assert "figcaption" not in post.summary
        assert "아키텍처 다이어그램" not in post.summary

    def test_image_present_only_in_raw_content_is_kept(self):
        """Provenance accepts a src that appears verbatim in the post HTML even
        if our own extractor missed it (lazy-loading, srcset, etc.)."""
        s = _summarizer()
        post = _post("a", content='<img data-src="https://cdn.example.com/lazy.png">')
        post.images = []
        s.summarizer = _FakeChain(
            [
                {
                    "summary": BODY
                    + '<img src="https://cdn.example.com/lazy.png">body',
                    "tags": [],
                    "urls": [],
                }
            ]
        )
        s._summarize_posts([post])
        assert "lazy.png" in post.summary

    def test_image_whose_query_is_entity_encoded_in_the_source_is_kept(self):
        # A srcset in the article HTML carries "?w=1200&amp;q=90"; the model
        # writes the decoded "&". That is the same image, and it used to be
        # dropped as "not in the source".
        url = "https://images.example.net/a/Saved.png?w=1200&q=90&fm=webp"
        s = _summarizer()
        post = _post(
            "a",
            content=f'<img srcset="{url.replace("&", "&amp;")} 1200w">',
        )
        post.images = []
        s.summarizer = _FakeChain(
            [{"summary": BODY + f'<img src="{url}">body', "tags": [], "urls": []}]
        )
        s._summarize_posts([post])
        assert "Saved.png" in post.summary

    def test_image_url_with_a_narrow_no_break_space_is_kept_and_encoded(self):
        # macOS screenshot names put U+202F before "PM"; the CDN serves the file
        # only under that exact name, and raw in a src it rendered broken.
        url = "https://cdn.example.com/2026/10/Screenshot at 1.27.14\u202fPM.png"
        s = _summarizer()
        post = _post("a", content=f'<p>text</p><img src="{url}">')
        post.images = [url]
        s.summarizer = _FakeChain(
            [{"summary": BODY + f'<img src="{url}">body', "tags": [], "urls": []}]
        )
        s._summarize_posts([post])
        assert "Screenshot%20at%201.27.14%E2%80%AFPM.png" in post.summary

    def test_image_whose_narrow_space_the_model_flattened_is_restored(self):
        # Seen in production: the model wrote "1.27.14 PM.png" for the article's
        # "1.27.14\u202fPM.png". That URL 403s, so the image used to be dropped.
        url = "https://cdn.example.com/Screenshot at 1.27.14\u202fPM.png"
        s = _summarizer()
        post = _post("a", content=f'<p>text</p><img src="{url}">')
        post.images = [url]
        flattened = url.replace("\u202f", " ")
        s.summarizer = _FakeChain(
            [{"summary": BODY + f'<img src="{flattened}">body', "tags": [], "urls": []}]
        )
        s._summarize_posts([post])
        assert "Screenshot%20at%201.27.14%E2%80%AFPM.png" in post.summary

    def test_an_image_mail_clients_cannot_show_is_dropped_with_its_caption(
        self, monkeypatch
    ):
        # Outlook shows a WebP's alt text, which then ran into the caption.
        webp = "https://cdn.example.com/chart.width-100.format-webp.webp"
        png = "https://cdn.example.com/arch.png"
        s = _summarizer()
        s.image_probe = lambda url: 0 if url == png else None
        post = _post("a", content=f'<img src="{webp}"><img src="{png}">')
        post.images = [webp, png]
        s.summarizer = _FakeChain(
            [
                {
                    "summary": BODY
                    + f'<figure><img alt="Chart" src="{webp}"><figcaption>차트입니다.'
                    f'</figcaption></figure><figure><img src="{png}"></figure>',
                    "tags": [],
                    "urls": [],
                }
            ]
        )
        s._summarize_posts([post])
        assert "webp" not in post.summary and "차트입니다" not in post.summary
        assert png in post.summary

    def test_a_webp_is_swapped_for_a_png_rendition_the_article_lists(self, monkeypatch):
        # NVIDIA serves WebP as the main file and PNG in its srcset.
        base = "https://cdn.example.com/chart"
        source = (
            f'<img src="{base}.webp" srcset="{base}.webp 2048w, {base}-300.png 300w, '
            f'{base}-1536.png 1536w, {base}-2048.png 2048w">'
        )
        s = _summarizer()
        s.image_probe = lambda url: 0 if url.endswith(".png") else None
        post = _post("a", content=source)
        post.images = [f"{base}.webp"]
        s.summarizer = _FakeChain(
            [
                {
                    "summary": BODY
                    + f'<figure><img src="{base}.webp"><figcaption>차트</figcaption>'
                    "</figure>",
                    "tags": [],
                    "urls": [],
                }
            ]
        )
        s._summarize_posts([post])
        # The widest rendition a mail client needs, not the largest file.
        assert f"{base}-1536.png" in post.summary
        assert ".webp" not in post.summary

    def test_images_not_checked_within_the_budget_are_dropped(self, monkeypatch):
        from app.application import summarize as module

        ticks = iter([0, 0, 1000])  # start, image a, image b
        html, dropped = module._drop_unrenderable_images(
            '<img src="https://x/a.png"><img src="https://x/b.png">',
            "",
            is_renderable=lambda url: 0,
            budget_seconds=60,
            clock=lambda: next(ticks),
        )
        assert "a.png" in html and dropped == ["https://x/b.png"]

    @pytest.mark.parametrize(
        ("width", "attr", "style"),
        [
            (120, "120", "max-width:100%;height:auto"),
            (2369, "712", "width:100%;max-width:712px;height:auto"),
            (0, "712", "width:100%;max-width:712px;height:auto"),
        ],
    )
    def test_a_narrow_image_keeps_its_own_width(self, width, attr, style):
        from bs4 import BeautifulSoup

        from app.application import summarize as module
        from app.domain.summary import SummaryOutput

        sanitized = SummaryOutput.model_validate(
            {"summary": '<p>x</p><img src="https://x/a.png">', "tags": [], "urls": []}
        ).summary
        html, _ = module._drop_unrenderable_images(
            sanitized, "", is_renderable=lambda url: width
        )
        img = BeautifulSoup(html, "html.parser").find("img")
        assert (img["width"], img["style"]) == (attr, style)

    def test_an_already_encoded_image_url_is_left_alone(self):
        url = "https://cdn.example.com/a%20b.png?w=1200&q=90"
        s = _summarizer()
        post = _post("a", content=f'<img src="{url}">')
        post.images = [url]
        s.summarizer = _FakeChain(
            [{"summary": BODY + f'<img src="{url}">body', "tags": [], "urls": []}]
        )
        s._summarize_posts([post])
        assert 'src="https://cdn.example.com/a%20b.png?w=1200&amp;q=90"' in post.summary


class TestProcessPostsCapBeforeSummarize:
    """max_posts must be applied BEFORE summarization so we don't pay to
    summarize posts that get discarded, and only the top-N are summarized."""

    def test_only_top_n_summarized(self):
        s = _summarizer(min_score=0.0, max_posts=2)
        summarized: list[str] = []

        # Spy: record which posts reach summarization.
        def fake_summarize(posts):
            for p in posts:
                p.summary = f"summary of {p.title}"
            summarized.extend(p.title for p in posts)
            return list(posts)

        s._summarize_posts = fake_summarize

        posts = [_post("low"), _post("high"), _post("mid")]
        # Filter assigns distinct scores so ranking is unambiguous.
        s.filter = _FakeChain(
            [
                {"score": "0.50", "reason": ""},
                {"score": "0.90", "reason": ""},
                {"score": "0.70", "reason": ""},
            ]
        )
        result = s.process_posts(posts)
        # Only the top 2 by score are summarized and returned, in rank order.
        assert [p.title for p in result] == ["high", "mid"]
        assert summarized == ["high", "mid"]
        assert "low" not in summarized

    def test_all_summaries_fail_returns_empty_and_records_reasons(self):
        """If every summary call fails, process_posts must return [] and record
        a reason per post so main.py's empty-digest guard + alert fire instead
        of silently emailing an article-less newsletter."""
        s = _summarizer(min_score=0.0)
        posts = [_post("a"), _post("b")]
        s.filter = _FakeChain(
            [
                {"score": "0.90", "reason": ""},
                {"score": "0.80", "reason": ""},
            ]
        )
        # Model returns None for every post (call failed even after fallback).
        s.summarizer = _FakeChain([None, None])
        assert s.process_posts(posts) == []
        reasons = [r for _p, r in s.filtered_out_posts]
        assert reasons.count("Summarization failed (no model response).") == 2

    def test_partial_summary_failure_keeps_successful_posts(self):
        """A post whose summary fails is dropped; successfully summarized posts
        still ship."""
        s = _summarizer(min_score=0.0)
        posts = [_post("ok"), _post("bad")]
        s.filter = _FakeChain(
            [
                {"score": "0.90", "reason": ""},
                {"score": "0.80", "reason": ""},
            ]
        )
        s.summarizer = _FakeChain(
            [{"summary": BODY + "good", "tags": [], "urls": []}, None]
        )
        result = s.process_posts(posts)
        assert [p.title for p in result] == ["ok"]
        assert any(
            r == "Summarization failed (no model response)."
            for _p, r in s.filtered_out_posts
        )

    def test_preexisting_summary_text_cannot_fake_success(self):
        """Regression: a post that already has text in ``summary`` (as every RSS
        post did, seeded from the feed teaser) must NOT be treated as
        successfully summarized when the model call fails — otherwise it ships
        the teaser as the article body while also being reported as dropped."""
        s = _summarizer(min_score=0.0)
        post = _post("a")
        post.summary = "Feed teaser text that is not a real summary."
        s.filter = _FakeChain([{"score": "0.90", "reason": ""}])
        s.summarizer = _FakeChain([None])
        assert s.process_posts([post]) == []


class TestSelectForDigest:
    """Line-up selection: relevance order, and the optional per-source cap."""

    def _scored(self, spec: list[tuple[str, str, float]]) -> list[Post]:
        posts = []
        for title, source, score in spec:
            p = _post(title, source=source)
            p.score = score
            posts.append(p)
        return posts

    def test_ranked_by_score_descending(self):
        s = _summarizer()
        posts = self._scored(
            [("low", "aws", 0.5), ("top", "meta", 0.9), ("mid", "google", 0.7)]
        )
        assert [p.title for p in s._select_for_digest(posts)] == ["top", "mid", "low"]

    def test_equal_scores_rank_the_newer_post_first(self):
        s = _summarizer()
        posts = self._scored([("older", "aws", 0.7), ("newer", "meta", 0.7)])
        posts[0].published_date -= timedelta(days=2)
        assert [p.title for p in s._select_for_digest(posts)] == ["newer", "older"]

    def test_cap_prefers_diverse_sources(self):
        s = _summarizer(max_posts=3, max_per_source=2)
        posts = self._scored(
            [
                ("aws1", "aws", 0.90),
                ("aws2", "aws", 0.88),
                ("aws3", "aws", 0.86),
                ("meta1", "meta", 0.80),
            ]
        )
        chosen = [p.title for p in s._select_for_digest(posts)]
        # The third AWS post is displaced by the best post from another source.
        assert chosen == ["aws1", "aws2", "meta1"]

    def test_cap_backfills_rather_than_shrinking_the_issue(self):
        """A cap must never reduce how many articles ship — only which ones."""
        s = _summarizer(max_posts=3, max_per_source=1)
        posts = self._scored(
            [("aws1", "aws", 0.90), ("aws2", "aws", 0.88), ("aws3", "aws", 0.86)]
        )
        chosen = [p.title for p in s._select_for_digest(posts)]
        assert chosen == ["aws1", "aws2", "aws3"]

    def test_backfilled_posts_are_re_ranked_into_score_order(self):
        s = _summarizer(max_posts=3, max_per_source=1)
        posts = self._scored(
            [("aws1", "aws", 0.90), ("aws2", "aws", 0.88), ("meta1", "meta", 0.80)]
        )
        # aws2 is backfilled after the capped pass picked aws1 and meta1, but it
        # outranks meta1 and must be listed before it.
        chosen = [p.title for p in s._select_for_digest(posts)]
        assert chosen == ["aws1", "aws2", "meta1"]

    def test_no_cap_keeps_pure_score_order(self):
        s = _summarizer(max_posts=2)
        posts = self._scored(
            [("aws1", "aws", 0.90), ("aws2", "aws", 0.88), ("meta1", "meta", 0.80)]
        )
        assert [p.title for p in s._select_for_digest(posts)] == ["aws1", "aws2"]

    def _with_products(self, spec: list[tuple[str, str, float]]) -> list[Post]:
        posts = self._scored([(t, "aws", score) for t, _, score in spec])
        for post, (_, product, _) in zip(posts, spec, strict=True):
            post.product = product
            # Same publish time, so ties keep the listed order.
            post.published_date = posts[0].published_date
        return posts

    def test_product_cap_spreads_tied_launches_of_one_source(self):
        s = _summarizer(max_posts=3, max_per_product=1)
        posts = self._with_products(
            [
                ("runtime", "Amazon Bedrock AgentCore", 0.95),
                ("search", "amazon bedrock agentcore ", 0.95),
                ("trainium", "AWS Trainium", 0.95),
                ("hyperpod", "Amazon SageMaker HyperPod", 0.95),
            ]
        )
        # Names compare case- and whitespace-insensitively.
        chosen = [p.title for p in s._select_for_digest(posts)]
        assert chosen == ["runtime", "trainium", "hyperpod"]

    def test_a_post_without_a_product_is_never_capped_by_it(self):
        # Two slots: if "" were one capped bucket, b would give way to c.
        s = _summarizer(max_posts=2, max_per_product=1)
        posts = self._with_products(
            [("a", "", 0.95), ("b", "N/A", 0.95), ("c", "Amazon Bedrock", 0.90)]
        )
        assert [p.title for p in s._select_for_digest(posts)] == ["a", "b"]

    def test_product_names_compare_without_case_punctuation_or_vendor(self):
        s = _summarizer(max_posts=2, max_per_product=1)
        posts = self._with_products(
            [
                ("a", "Amazon Bedrock AgentCore", 0.95),
                ("b", "Bedrock AgentCore.", 0.95),
                ("c", "AWS Trainium", 0.90),
            ]
        )
        assert [p.title for p in s._select_for_digest(posts)] == ["a", "c"]

    def test_product_cap_backfills_rather_than_shrinking_the_issue(self):
        s = _summarizer(max_posts=3, max_per_product=1)
        posts = self._with_products(
            [
                ("a", "Amazon Bedrock", 0.95),
                ("b", "Amazon Bedrock", 0.90),
                ("c", "Amazon Bedrock", 0.85),
            ]
        )
        assert [p.title for p in s._select_for_digest(posts)] == ["a", "b", "c"]

    def test_source_and_product_caps_both_apply(self):
        s = _summarizer(max_posts=2, max_per_source=1, max_per_product=1)
        posts = self._scored(
            [
                ("aws1", "aws", 0.95),
                ("meta1", "meta", 0.95),
                ("aws2", "aws", 0.90),
                ("meta2", "meta", 0.85),
            ]
        )
        for post, product in zip(posts, ("Llama", "Llama", "", "Other"), strict=True):
            post.product = product
            post.published_date = posts[0].published_date
        # meta1 shares aws1's product, aws2 shares its source; dropping either
        # cap would let one of them in ahead of meta2.
        assert [p.title for p in s._select_for_digest(posts)] == ["aws1", "meta2"]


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
        s = _summarizer(min_score=0.5)
        s.filter = _FakeChain([{"score": "0.95", "reason": "r", "product": raw}])
        (post,) = s._filter_posts([_post("a")])
        assert post.product == stored


class TestFilterInputIsProseNotMarkup:
    """Filtering is ~74% of this pipeline's Bedrock cost and its input was raw
    HTML, of which ~87% was markup on a real run (77,417 chars of HTML around
    5,669 chars of article). The rubric scores topic and quality, which live in
    the prose, so the markup was pure spend."""

    def _captured_inputs(self, summarizer, posts):
        captured: list[dict] = []

        class _Capture(_FakeChain):
            def batch(self, inputs, config=None, return_exceptions=False):
                captured.extend(inputs)
                return [{"score": "0.90", "reason": ""} for _ in inputs]

        summarizer.filter = _Capture([])
        summarizer._filter_posts(posts)
        return captured

    def test_markup_stripped_from_filter_input(self):
        s = _summarizer(min_score=0.0)
        html = (
            '<div class="nav"><script>var a=1;</script>'
            "<style>.x{color:red}</style><p>Real article prose here.</p></div>"
        )
        captured = self._captured_inputs(s, [_post("a", content=html)])
        sent = captured[0]["post"]
        assert "Real article prose here." in sent
        assert "<script>" not in sent and "class=" not in sent
        assert len(sent) < len(html)

    def _captured_summary_input(self, summarizer, post) -> str:
        captured: list[dict] = []

        class _Capture(_FakeChain):
            def batch(self, inputs, config=None, return_exceptions=False):
                captured.extend(inputs)
                return [{"summary": BODY + "ok", "tags": [], "urls": []}]

        summarizer.summarizer = _Capture([])
        summarizer._summarize_posts([post])
        return captured[0]["post"]

    def test_summarization_still_receives_html_not_prose(self):
        """Only the FILTER gets prose. The summarizer needs the markup: code
        blocks, tables and image URLs are all markup, and the prompt asks for
        them explicitly."""
        s = _summarizer(min_score=0.0)
        html = (
            '<p>Body</p><img src="https://cdn.example.com/x.png">'
            "<pre><code>x = 1</code></pre><table><tr><td>1</td></tr></table>"
        )
        sent = self._captured_summary_input(s, _post("a", content=html))
        for fragment in ("<img", "<pre>", "<code>", "<table>", "cdn.example.com/x.png"):
            assert fragment in sent

    def test_site_furniture_is_stripped_from_summarization_input(self):
        """Keeping the markup does not mean keeping the whole page. Measured -37%
        on real input tokens; nav bars and scripts are not the article."""
        s = _summarizer(min_score=0.0)
        html = (
            '<nav><a href="/x">Home</a></nav><script>var a=1;</script>'
            "<footer>(c) 2026</footer>"
            '<div class="wrap" data-track="7" style="color:red">'
            "<p>Real article prose here.</p></div>"
        )
        sent = self._captured_summary_input(s, _post("a", content=html))
        assert "Real article prose here." in sent
        for gone in ("<nav>", "<script>", "<footer>", "data-track", "style=", "class="):
            assert gone not in sent

    def test_lazy_loaded_images_in_noscript_survive(self):
        """NVIDIA's blog leaves a data: placeholder in the visible markup and puts
        the real <img src> inside <noscript> — 7 of 15 images on one measured
        page. Dropping noscript would throw away the figures the summary is
        supposed to include."""
        s = _summarizer(min_score=0.0)
        html = (
            '<p>Body</p><img src="data:image/svg+xml,placeholder">'
            '<noscript><img src="https://cdn.example.com/real-figure.png"></noscript>'
        )
        sent = self._captured_summary_input(s, _post("a", content=html))
        assert "cdn.example.com/real-figure.png" in sent

    def test_flag_restores_raw_html_for_summarization(self):
        s = _summarizer(min_score=0.0, summarize_on_cleaned_html=False)
        html = "<nav>Home</nav><p>Body</p>"
        assert self._captured_summary_input(s, _post("a", content=html)) == html

    def test_flag_restores_raw_html_for_filtering(self):
        s = _summarizer(min_score=0.0, filter_on_visible_text=False)
        html = "<p>Prose</p>"
        captured = self._captured_inputs(s, [_post("a", content=html)])
        assert captured[0]["post"] == html


class TestFilterThinkingWarning:
    """The thinking warning must not claim temperature=1.0 sampling on a model
    that takes no temperature at all — those are non-deterministic regardless."""

    @staticmethod
    def _build_filter(model_id, caplog, propagating_logger):
        from langchain_core.runnables import RunnableLambda

        from app.adapters.bedrock import BedrockLanguageModelFactory

        s = _summarizer(filtering_model_id=model_id, filtering_enable_thinking=True)
        factory = BedrockLanguageModelFactory.__new__(BedrockLanguageModelFactory)
        factory.get_model = lambda **kwargs: RunnableLambda(lambda x: x)
        s.llm_factory = factory
        with caplog.at_level("WARNING"):
            s._create_filter(model_id, use_thinking=True)
        messages = [r.getMessage() for r in caplog.records]
        assert messages, "no warning logged"
        return messages

    def test_sampling_model_names_temperature(self, caplog, propagating_logger):
        messages = self._build_filter(
            LanguageModelId.CLAUDE_V4_6_SONNET, caplog, propagating_logger
        )
        assert any("temperature=1.0" in m for m in messages)

    @pytest.mark.parametrize(
        "model_id",
        [
            LanguageModelId.CLAUDE_V5_SONNET,
            LanguageModelId.CLAUDE_V5_5_SONNET,
            LanguageModelId.CLAUDE_V5_5_OPUS,
            LanguageModelId.CLAUDE_V5_5_HAIKU,
            LanguageModelId.CLAUDE_V5_1_FABLE,
        ],
    )
    def test_no_sampling_model_does_not_claim_temperature(
        self, caplog, propagating_logger, model_id
    ):
        messages = self._build_filter(model_id, caplog, propagating_logger)
        assert not any("temperature" in m for m in messages)
        assert any("NOT deterministic" in m for m in messages)


class TestUnusableSummariesDoNotShip:
    """The parser only checks that a <summary> tag exists; a refusal or an
    empty answer the repair model wrapped in tags must not become a card."""

    @pytest.mark.parametrize(
        "summary",
        [
            "<p>죄송하지만 이 글은 요약할 수 없습니다.</p>",
            "<p>" + "This summary is long but written in English. " * 60 + "</p>",
        ],
    )
    def test_rejected_and_recorded(self, summary):
        s = _summarizer()
        post = _post("a")
        s.summarizer = _FakeChain([{"summary": summary, "tags": [], "urls": []}])
        assert s._summarize_posts([post]) == []
        [(_, reason)] = s.filtered_out_posts
        assert reason.startswith("Summarization failed")
        assert post.summary == ""

    def test_markup_does_not_count_toward_the_floor(self):
        # A short refusal padded with markup is still a short refusal.
        padding = "<span></span>" * 400
        s = _summarizer()
        s.summarizer = _FakeChain(
            [
                {
                    "summary": f"<p>{padding}요약할 수 없습니다.</p>",
                    "tags": [],
                    "urls": [],
                }
            ]
        )
        assert s._summarize_posts([_post("a")]) == []

    def test_english_floor_applies_to_english_runs(self):
        from app.domain.constants import Language

        s = _summarizer(language=Language.EN)
        short = "<p>" + "A short English answer. " * 20 + "</p>"
        long = "<p>" + "A genuinely long English summary sentence here. " * 70 + "</p>"
        s.summarizer = _FakeChain(
            [
                {"summary": short, "tags": [], "urls": []},
                {"summary": long, "tags": [], "urls": []},
            ]
        )
        kept = s._summarize_posts([_post("short"), _post("long")])
        assert [p.title for p in kept] == ["long"]

    def test_a_real_summary_ships(self):
        s = _summarizer()
        post = _post("a")
        s.summarizer = _FakeChain([{"summary": BODY, "tags": [], "urls": []}])
        assert s._summarize_posts([post]) == [post]


class TestSanitizerDropsComments:
    def test_outlook_conditional_comment_is_removed(self):
        from app.domain.summary import _sanitize_html

        html = (
            '<p>ok</p><!--[if mso]><a href="javascript:alert(1)">x</a>'
            '<form action="https://evil"></form><![endif]-->'
        )
        cleaned = _sanitize_html(html)
        assert cleaned == "<p>ok</p>"


class TestOneLinerKeepsAngleBrackets:
    def test_escaped_generics_survive_the_parse_and_the_cleanup(self):
        # The parser read one_liner as text (decoding once) and _clean_one_liner
        # decoded again, so "List&lt;String&gt;" reached the card as "List".
        from app.application.llm_batching import HTMLTagOutputParser
        from app.application.prompts.prompts import SummarizationPrompt
        from app.application.summarize import Summarizer
        from app.domain.summary import SummaryOutput

        parser = HTMLTagOutputParser(
            tag_names=SummarizationPrompt.output_variables,
            required_tags=["summary"],
            text_tags=Summarizer.SUMMARY_TEXT_TAGS,
        )
        raw = (
            f"<summary>{BODY}</summary>"
            "<one_liner>Java의 List&lt;String&gt; 대신 Stream&lt;T&gt;를 씁니다.</one_liner>"
            "<tags>C&amp;C++, Streams</tags><urls></urls>"
        )
        out = SummaryOutput.model_validate(parser.parse(raw))
        assert "List<String>" in out.one_liner
        assert "Stream<T>" in out.one_liner
        assert out.tags[0] == "C&C++"


class TestSanitizerAllowList:
    """The summary is rendered with | safe, so this loop is a trust boundary."""

    @pytest.mark.parametrize(
        ("html", "forbidden"),
        [
            ('<iframe src="https://evil.example"></iframe>', "<iframe"),
            ('<form action="https://phish.example"><input name="pw"></form>', "<form"),
            ('<svg onload="alert(1)"><circle/></svg>', "onload"),
            ('<object data="https://evil.example/x.swf"></object>', "<object"),
            ('<base href="https://evil.example/">', "<base"),
            (
                '<meta http-equiv="refresh" content="0;url=https://evil.example">',
                "<meta",
            ),
            ('<p onclick="steal()">text</p>', "onclick"),
            ('<a href="javascript:alert(1)">x</a>', "javascript:"),
            ('<img src="javascript:alert(1)">', "javascript:"),
            ('<img src="data:text/html;base64,PHNjcmlwdD4=">', "data:"),
            ("<script>alert(1)</script>", "alert(1)"),
        ],
    )
    def test_active_content_is_removed(self, html, forbidden):
        from app.domain.summary import _sanitize_html

        assert forbidden not in _sanitize_html(html)

    def test_allowed_content_survives(self):
        from app.domain.summary import _sanitize_html

        html = '<p>See <a href="https://ok.example">this</a> and <strong>that</strong>.</p>'
        assert _sanitize_html(html) == html


class TestFailedSummariesAreReplaced:
    """A failed summary used to leave the issue a card short even when other
    posts had passed the filter — and it was usually the top-ranked one."""

    class _Chain:
        def __init__(self, failing: set[str]):
            self.failing = failing
            self.calls: list[str] = []

        def batch(self, inputs, config=None, return_exceptions=False):
            out = []
            for item in inputs:
                title = item["post"].split("|")[0]
                self.calls.append(title)
                out.append(
                    None
                    if title in self.failing
                    else {"summary": BODY, "tags": [], "urls": []}
                )
            return out

        def invoke(self, single):
            raise AssertionError("not used")

    @staticmethod
    def _ranked(n: int) -> list:
        posts = [_post(f"p{i}", content=f"p{i}|" + "본문 " * 400) for i in range(n)]
        for i, post in enumerate(posts):
            post.score = 0.9 - 0.05 * i
        return posts

    def test_the_next_ranked_post_fills_the_slot(self, monkeypatch):
        s = _summarizer(max_posts=3, summarize_on_cleaned_html=False)
        s.summarizer = self._Chain(failing={"p0"})
        monkeypatch.setattr(s, "_finalize_summary", lambda post, html: html)
        kept = s._summarize_lineup(self._ranked(6))
        assert [p.title for p in kept] == ["p1", "p2", "p3"]
        # Only the replacement was summarized in the second round.
        assert s.summarizer.calls == ["p0", "p1", "p2", "p3"]

    def test_backfill_is_bounded_when_summaries_keep_failing(self, monkeypatch):
        s = _summarizer(max_posts=2, summarize_on_cleaned_html=False)
        s.summarizer = self._Chain(failing={f"p{i}" for i in range(10)})
        monkeypatch.setattr(s, "_finalize_summary", lambda post, html: html)
        assert s._summarize_lineup(self._ranked(10)) == []
        # The first line-up plus MAX_BACKFILL_ROUNDS refills of two posts each.
        assert len(s.summarizer.calls) == 2 * (1 + s.MAX_BACKFILL_ROUNDS)


class TestFailureReasonsAreRecognisable:
    """main's "Model Failures" alert matches reasons by prefix. Every failure path
    here must produce one, and a verdict must not — or a reworded message
    silences the alert, or every quiet week pages someone."""

    @staticmethod
    def _reasons_after_filter(response) -> list[str]:
        s = _summarizer(min_score=0.7)
        s.filter = _FakeChain([response])
        s._filter_posts([_post("a")])
        return [reason for _, reason in s.filtered_out_posts]

    @staticmethod
    def _reasons_after_summary(response) -> list[str]:
        s = _summarizer()
        s.summarizer = _FakeChain([response])
        s._summarize_posts([_post("a")])
        return [reason for _, reason in s.filtered_out_posts]

    @pytest.mark.parametrize(
        "response",
        [
            None,  # no model response
            {"reason": "x"},  # no score
            {"score": "8.5", "reason": "x"},  # out of range
            {"score": "high", "reason": "x"},  # unparseable
        ],
    )
    def test_filter_failures(self, response):
        from app.domain.summary import MODEL_FAILURE_PREFIXES

        [reason] = self._reasons_after_filter(response)
        assert reason.startswith(MODEL_FAILURE_PREFIXES), reason

    @pytest.mark.parametrize(
        "response",
        [
            None,  # no model response
            {
                "summary": "<p>요약할 수 없습니다.</p>",
                "tags": [],
                "urls": [],
            },  # unusable
            {"tags": [], "urls": []},  # fails SummaryOutput validation
        ],
    )
    def test_summary_failures(self, response):
        from app.domain.summary import MODEL_FAILURE_PREFIXES

        [reason] = self._reasons_after_summary(response)
        assert reason.startswith(MODEL_FAILURE_PREFIXES), reason

    @pytest.mark.parametrize("response", [{"score": "0.2", "reason": "Off topic."}])
    def test_a_low_score_verdict_is_not_a_failure(self, response):
        from app.domain.summary import MODEL_FAILURE_PREFIXES

        [reason] = self._reasons_after_filter(response)
        assert not reason.startswith(MODEL_FAILURE_PREFIXES)

    def test_a_thin_post_is_not_a_failure(self):
        from app.domain.summary import MODEL_FAILURE_PREFIXES

        s = _summarizer(min_content_length=600)
        s._gate_by_content_length([_post("thin", content="<p>short</p>")])
        [(_, reason)] = s.filtered_out_posts
        assert not reason.startswith(MODEL_FAILURE_PREFIXES)


class TestBackticksBecomeCode:
    """Markdown is not processed inside HTML, so backticks would show verbatim."""

    def test_a_backtick_span_in_prose_becomes_code(self):
        from app.domain.summary import postprocess_summary

        out = postprocess_summary("<p>Set `--tp 2` and `PD_BUFFER` first.</p>")
        assert out == (
            "<p>Set <code>--tp 2</code> and <code>PD_BUFFER</code> first.</p>"
        )

    def test_backticks_inside_a_code_block_are_left_alone(self):
        from app.domain.summary import postprocess_summary

        html = "<pre><code>echo `date`</code></pre>"
        assert postprocess_summary(html) == html

    def test_escaped_text_in_a_span_stays_escaped(self):
        from app.domain.summary import postprocess_summary

        out = postprocess_summary("<p>Check `a &lt; b` here.</p>")
        assert out == "<p>Check <code>a &lt; b</code> here.</p>"


class TestFitLength:
    """An over-long summary is sent back once; nothing about it may lose the card."""

    LONG = (
        "<p>" + "측정값과 메커니즘을 설명하는 긴 문장입니다. " * 330 + "</p>"
    )  # ~7,600

    class _Shortener:
        def __init__(self, answer):
            self.answer, self.calls = answer, []

        def invoke(self, inputs):
            self.calls.append(inputs)
            if isinstance(self.answer, Exception):
                raise self.answer
            return {"summary": self.answer}

    def _fit(self, monkeypatch, summary, answer):
        from app.application import llm_batching
        from app.domain.summary import SummaryOutput

        monkeypatch.setattr(llm_batching.time, "sleep", lambda _s: None)
        s = _summarizer()
        s.shortener = (
            answer if isinstance(answer, self._Shortener) else self._Shortener(answer)
        )
        output = SummaryOutput.model_validate({"summary": summary})
        finalized = s._finalize_summary(_post("a"), output.summary)
        return s, s._fit_length(_post("a"), output, finalized)

    def test_a_summary_within_tolerance_is_not_sent_back(self, monkeypatch):
        s, out = self._fit(monkeypatch, BODY, "unused")
        assert s.shortener.calls == [] and out.startswith("<p>")

    def test_an_over_long_summary_is_shortened_once(self, monkeypatch):
        short = "<p>" + "줄인 요약 문장입니다. " * 300 + "</p>"
        s, out = self._fit(monkeypatch, self.LONG, short)
        assert len(s.shortener.calls) == 1
        assert s.shortener.calls[0]["limit"] == 6000
        assert s.shortener.calls[0]["measured"] > 6600
        # The rewrite aims at the band's middle, with the cut spelled out.
        assert s.shortener.calls[0]["target"] == 5000
        assert s.shortener.calls[0]["cut"] == s.shortener.calls[0]["measured"] - 5000
        assert "줄인 요약" in out

    def test_a_rewrite_still_over_gets_one_more_round_then_ships(self, monkeypatch):
        class _Halfway(self._Shortener):
            def invoke(self, inputs):
                self.calls.append(inputs)
                # Each round cuts only part of the excess, as rewrites do.
                return {
                    "summary": "<p>"
                    + "짧아진 문장입니다. " * (650 - 30 * len(self.calls))
                    + "</p>"
                }

        s, out = self._fit(monkeypatch, self.LONG, _Halfway(None))
        assert len(s.shortener.calls) == s.MAX_SHORTENING_ROUNDS
        # The second round is measured on the first rewrite, not the original.
        assert s.shortener.calls[1]["measured"] < s.shortener.calls[0]["measured"]
        assert "짧아진" in out

    @pytest.mark.parametrize(
        "answer",
        [
            ValueError("malformed"),
            "<p>" + "더 길게 늘린 문장입니다. " * 600 + "</p>",
            "<p>짧음</p>",  # below the usable floor
        ],
    )
    def test_a_failed_or_worse_rewrite_keeps_the_original(self, monkeypatch, answer):
        _, out = self._fit(monkeypatch, self.LONG, answer)
        assert "측정값과 메커니즘" in out

    def test_a_rewrite_that_drops_every_code_block_keeps_the_original(
        self, monkeypatch
    ):
        """The length check alone would accept a rewrite that met the budget by
        deleting the feature's code."""
        with_code = self.LONG + "<pre><code>client.invoke(model_id)</code></pre>"
        short = "<p>" + "줄인 요약 문장입니다. " * 300 + "</p>"
        _, out = self._fit(monkeypatch, with_code, short)
        assert "<pre>" in out and "측정값과 메커니즘" in out

    def test_a_rewrite_that_drops_only_the_setup_code_is_kept(self, monkeypatch):
        """The prompt says to delete setup-only code first; that rewrite is the
        one it asked for."""
        two_blocks = (
            self.LONG
            + "<pre><code>pip install sdk</code></pre>"
            + "<pre><code>client.invoke(model_id)</code></pre>"
        )
        short = (
            "<p>" + "줄인 요약 문장입니다. " * 300 + "</p>"
            "<pre><code>client.invoke(model_id)</code></pre>"
        )
        _, out = self._fit(monkeypatch, two_blocks, short)
        assert "줄인 요약" in out and "pip install" not in out

    def test_a_rewrite_that_drops_a_table_keeps_the_original(self, monkeypatch):
        with_table = self.LONG + "<table><tr><td>p50</td><td>12 ms</td></tr></table>"
        short = "<p>" + "줄인 요약 문장입니다. " * 300 + "</p>"
        _, out = self._fit(monkeypatch, with_table, short)
        assert "<table" in out and "측정값과 메커니즘" in out


@pytest.mark.parametrize(
    ("language", "limit"), [(Language.KO, 6000), (Language.EN, 2000)]
)
def test_the_real_shortening_prompt_formats_and_parses(language, limit):
    """The fakes above skip the prompt; a wrong input key or a stray brace in
    it would only log a warning in production, so format the real one."""
    from langchain_core.messages import AIMessage

    from app.application.llm_batching import HTMLTagOutputParser
    from app.application.prompts.prompts import SummaryLengthPrompt

    seen = {}

    def model(prompt):
        seen["text"] = prompt.to_string()
        return AIMessage(content="<summary><p>shorter</p></summary>")

    s = _summarizer(language=language)
    s.shortener = (
        SummaryLengthPrompt.for_language(language).get_prompt()
        | RunnableLambda(model)
        | HTMLTagOutputParser(tag_names=["summary"], required_tags=["summary"])
    )
    assert (
        s._shorten("<p>{literal braces} draft</p>", 7000)["summary"] == "<p>shorter</p>"
    )
    assert str(limit) in seen["text"] and "7000" in seen["text"]
    assert "{literal braces} draft" in seen["text"]


class TestShortenerModel:
    """Cutting a finished draft to length needs no analysis: with thinking on,
    one shortening call cost more output tokens than any summary in prod."""

    def test_the_shortener_runs_without_thinking_under_its_own_stage(self):
        from app.adapters.bedrock import BedrockLanguageModelFactory

        s = _summarizer(summarization_enable_thinking=True)
        requested: list[dict] = []
        factory = BedrockLanguageModelFactory.__new__(BedrockLanguageModelFactory)

        def get_model(**kwargs):
            requested.append(kwargs)
            return RunnableLambda(lambda x: x)

        factory.get_model = get_model
        s.llm_factory = factory
        model = s.settings.summarization_model_id
        s._create_summarizer(model, model, use_thinking=True)
        by_stage = {kwargs["stage"]: kwargs for kwargs in requested}
        assert by_stage["summarization"]["enable_thinking"] is True
        assert by_stage["summary-shortening"]["enable_thinking"] is False
        assert by_stage["summary-shortening"]["model_id"] == model


class TestImpactTieBreak:
    """The rubric's anchors tie often; the filter's impact decides among equal
    scores before recency does."""

    def test_equal_scores_rank_the_bigger_news_first(self):
        s = _summarizer(max_posts=2)
        newer, bigger, older = (_post(t) for t in ("newer", "bigger", "older"))
        for post, impact, days in ((newer, 1, 0), (bigger, 3, 2), (older, 2, 3)):
            post.score = 0.95
            post.impact = impact
            post.published_date -= timedelta(days=days)
        assert [p.title for p in s._select_for_digest([newer, bigger, older])] == [
            "bigger",
            "older",
        ]

    def test_impact_never_outranks_a_higher_score(self):
        s = _summarizer()
        low, high = _post("low"), _post("high")
        low.score, low.impact = 0.90, 3
        high.score, high.impact = 0.95, 1
        assert [p.title for p in s._select_for_digest([low, high])] == ["high", "low"]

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
        s = _summarizer(min_score=0.5)
        s.filter = _FakeChain([{"score": "0.95", "reason": "r", "impact": raw}])
        (post,) = s._filter_posts([_post("a")])
        assert post.impact == stored
