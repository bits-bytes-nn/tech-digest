"""The writer: the model's answer becomes a summary or a reason, its images are ones mail
clients show, and no edit of a finished draft can lose the card. The source check is in
test_summary_review."""

from __future__ import annotations

import pytest
from langchain_core.runnables import RunnableLambda

from app.application.write import MAX_SHORTENING_ROUNDS, SummaryWriter
from app.domain.summary import (
    MODEL_FAILURE_PREFIXES,
    SUMMARY_MAX_CHARS,
    SummaryOutput,
)
from tests.fakes import BODY, Chain, Models, make_post, options, writer


class TestSummarizePosts:
    def test_summary_tags_urls_set(self):
        s = writer()
        post = make_post("a")
        s.drafter = Chain(
            [
                {
                    "summary": BODY + "Real summary content.",
                    "tags": "RAG, LLM",
                    "urls": [],
                }
            ]
        )
        assert s.write([post])[0] == [post]
        assert "Real summary content." in post.summary
        # Tags preserve first-seen (relevance) order, not alphabetical.
        assert post.tags == ["RAG", "LLM"]

    def test_none_summary_aligned_no_crash(self):
        s = writer()
        posts = [make_post("a"), make_post("b")]
        s.drafter = Chain([None, {"summary": BODY + "Second.", "tags": [], "urls": []}])
        assert s.write(posts)[0] == [posts[1]]
        assert posts[0].summary == ""  # failed item untouched
        assert "Second." in posts[1].summary

    def test_malformed_summary_logged_not_raised(self):
        s = writer()
        post = make_post("a")
        # Missing 'summary' key -> SummaryOutput validation fails -> logged.
        s.drafter = Chain([{"tags": "X", "urls": []}])
        assert s.write([post])[0] == []
        assert post.summary == ""

    def test_one_liner_captured_and_flattened(self):
        s = writer()
        post = make_post("a")
        s.drafter = Chain(
            [
                {
                    "summary": BODY + "Body.",
                    "one_liner": "<b>Cuts latency</b>\n  by 40%.",
                    "tags": [],
                    "urls": [],
                }
            ]
        )
        s.write([post])
        # Markup stripped (it is autoescaped at render time) and collapsed to one
        # line so it cannot break the single-line lede layout.
        assert post.one_liner == "Cuts latency by 40%."

    def test_hallucinated_image_dropped_real_one_kept(self):
        """An <img> the source article never contained renders as a broken image
        in the delivered mail, so it must not survive."""
        real = "https://cdn.example.com/real.png"
        s = writer()
        post = make_post("a", content=f'<p>text</p><img src="{real}">')
        post.images = [real]
        s.drafter = Chain(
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
        s.write([post])
        assert real in post.summary
        assert "invented.png" not in post.summary

    def test_a_dropped_image_takes_its_caption_with_it(self):
        s = writer()
        post = make_post("a", content="<p>text</p>")
        post.images = []
        s.drafter = Chain(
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
        s.write([post])
        assert "figcaption" not in post.summary
        assert "아키텍처 다이어그램" not in post.summary

    def test_image_present_only_in_raw_content_is_kept(self):
        """Provenance accepts a src that appears verbatim in the post HTML even
        if our own extractor missed it (lazy-loading, srcset, etc.)."""
        s = writer()
        post = make_post(
            "a", content='<img data-src="https://cdn.example.com/lazy.png">'
        )
        post.images = []
        s.drafter = Chain(
            [
                {
                    "summary": BODY
                    + '<img src="https://cdn.example.com/lazy.png">body',
                    "tags": [],
                    "urls": [],
                }
            ]
        )
        s.write([post])
        assert "lazy.png" in post.summary

    def test_image_whose_query_is_entity_encoded_in_the_source_is_kept(self):
        # A srcset in the article HTML carries "?w=1200&amp;q=90"; the model
        # writes the decoded "&". That is the same image, and it used to be
        # dropped as "not in the source".
        url = "https://images.example.net/a/Saved.png?w=1200&q=90&fm=webp"
        s = writer()
        post = make_post(
            "a",
            content=f'<img srcset="{url.replace("&", "&amp;")} 1200w">',
        )
        post.images = []
        s.drafter = Chain(
            [{"summary": BODY + f'<img src="{url}">body', "tags": [], "urls": []}]
        )
        s.write([post])
        assert "Saved.png" in post.summary

    def test_image_url_with_a_narrow_no_break_space_is_kept_and_encoded(self):
        # macOS screenshot names put U+202F before "PM"; the CDN serves the file
        # only under that exact name, and raw in a src it rendered broken.
        url = "https://cdn.example.com/2026/10/Screenshot at 1.27.14\u202fPM.png"
        s = writer()
        post = make_post("a", content=f'<p>text</p><img src="{url}">')
        post.images = [url]
        s.drafter = Chain(
            [{"summary": BODY + f'<img src="{url}">body', "tags": [], "urls": []}]
        )
        s.write([post])
        assert "Screenshot%20at%201.27.14%E2%80%AFPM.png" in post.summary

    def test_image_whose_narrow_space_the_model_flattened_is_restored(self):
        # Seen in production: the model wrote "1.27.14 PM.png" for the article's
        # "1.27.14\u202fPM.png". That URL 403s, so the image used to be dropped.
        url = "https://cdn.example.com/Screenshot at 1.27.14\u202fPM.png"
        s = writer()
        post = make_post("a", content=f'<p>text</p><img src="{url}">')
        post.images = [url]
        flattened = url.replace("\u202f", " ")
        s.drafter = Chain(
            [{"summary": BODY + f'<img src="{flattened}">body', "tags": [], "urls": []}]
        )
        s.write([post])
        assert "Screenshot%20at%201.27.14%E2%80%AFPM.png" in post.summary

    def test_an_image_mail_clients_cannot_show_is_dropped_with_its_caption(self):
        # Outlook shows a WebP's alt text, which then ran into the caption.
        webp = "https://cdn.example.com/chart.width-100.format-webp.webp"
        png = "https://cdn.example.com/arch.png"
        s = writer()
        s.image_probe = lambda url: 0 if url == png else None
        post = make_post("a", content=f'<img src="{webp}"><img src="{png}">')
        post.images = [webp, png]
        s.drafter = Chain(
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
        s.write([post])
        assert "webp" not in post.summary and "차트입니다" not in post.summary
        assert png in post.summary

    def test_a_webp_is_swapped_for_a_png_rendition_the_article_lists(self):
        # NVIDIA serves WebP as the main file and PNG in its srcset.
        base = "https://cdn.example.com/chart"
        source = (
            f'<img src="{base}.webp" srcset="{base}.webp 2048w, {base}-300.png 300w, '
            f'{base}-1536.png 1536w, {base}-2048.png 2048w">'
        )
        s = writer()
        s.image_probe = lambda url: 0 if url.endswith(".png") else None
        post = make_post("a", content=source)
        post.images = [f"{base}.webp"]
        s.drafter = Chain(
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
        s.write([post])
        # The widest rendition a mail client needs, not the largest file.
        assert f"{base}-1536.png" in post.summary
        assert ".webp" not in post.summary

    def test_images_not_checked_within_the_budget_are_dropped(self):
        from app.application import write as module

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

        from app.application import write as module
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
        s = writer()
        post = make_post("a", content=f'<img src="{url}">')
        post.images = [url]
        s.drafter = Chain(
            [{"summary": BODY + f'<img src="{url}">body', "tags": [], "urls": []}]
        )
        s.write([post])
        assert 'src="https://cdn.example.com/a%20b.png?w=1200&amp;q=90"' in post.summary


class TestTheModelGetsTheArticleNotThePage:
    @staticmethod
    def _sent(html: str) -> str:
        s = writer([{"summary": BODY, "tags": [], "urls": []}])
        s.write([make_post("a", content=html)])
        return s.drafter.inputs[0]["post"]

    def test_summarization_still_receives_html_not_prose(self):
        """Only the FILTER gets prose. The summarizer needs the markup: code
        blocks, tables and image URLs are all markup, and the prompt asks for
        them explicitly."""
        html = (
            '<p>Body</p><img src="https://cdn.example.com/x.png">'
            "<pre><code>x = 1</code></pre><table><tr><td>1</td></tr></table>"
        )
        sent = self._sent(html)
        for fragment in ("<img", "<pre>", "<code>", "<table>", "cdn.example.com/x.png"):
            assert fragment in sent

    def test_site_furniture_is_stripped_from_summarization_input(self):
        """Keeping the markup does not mean keeping the whole page. Measured -37%
        on real input tokens; nav bars and scripts are not the article."""
        html = (
            '<nav><a href="/x">Home</a></nav><script>var a=1;</script>'
            "<footer>(c) 2026</footer>"
            '<div class="wrap" data-track="7" style="color:red">'
            "<p>Real article prose here.</p></div>"
        )
        sent = self._sent(html)
        assert "Real article prose here." in sent
        for gone in ("<nav>", "<script>", "<footer>", "data-track", "style=", "class="):
            assert gone not in sent

    def test_lazy_loaded_images_in_noscript_survive(self):
        """NVIDIA's blog leaves a data: placeholder in the visible markup and puts
        the real <img src> inside <noscript> — 7 of 15 images on one measured
        page. Dropping noscript would throw away the figures the summary is
        supposed to include."""
        html = (
            '<p>Body</p><img src="data:image/svg+xml,placeholder">'
            '<noscript><img src="https://cdn.example.com/real-figure.png"></noscript>'
        )
        sent = self._sent(html)
        assert "cdn.example.com/real-figure.png" in sent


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
        s = writer()
        post = make_post("a")
        s.drafter = Chain([{"summary": summary, "tags": [], "urls": []}])
        _, [(_, reason)] = s.write([post])
        assert reason.startswith("Summarization failed")
        assert post.summary == ""

    def test_markup_does_not_count_toward_the_floor(self):
        # A short refusal padded with markup is still a short refusal.
        padding = "<span></span>" * 400
        s = writer()
        s.drafter = Chain(
            [
                {
                    "summary": f"<p>{padding}요약할 수 없습니다.</p>",
                    "tags": [],
                    "urls": [],
                }
            ]
        )
        assert s.write([make_post("a")])[0] == []

    def test_a_real_summary_ships(self):
        s = writer()
        post = make_post("a")
        s.drafter = Chain([{"summary": BODY, "tags": [], "urls": []}])
        assert s.write([post])[0] == [post]


class TestOneLinerKeepsAngleBrackets:
    def test_escaped_generics_survive_the_parse_and_the_cleanup(self):
        # The parser read one_liner as text (decoding once) and _clean_one_liner
        # decoded again, so "List&lt;String&gt;" reached the card as "List".
        from app.application.llm_batching import HTMLTagOutputParser
        from app.application.prompts.prompts import SummarizationPrompt
        from app.application.write import SUMMARY_TEXT_TAGS
        from app.domain.summary import SummaryOutput

        parser = HTMLTagOutputParser(
            tag_names=SummarizationPrompt.output_variables,
            required_tags=["summary"],
            text_tags=SUMMARY_TEXT_TAGS,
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


class TestFailureReasonsAreRecognisable:
    """main's "Model Failures" alert matches reasons by prefix. Every failure path
    here must produce one, and a verdict must not — or a reworded message
    silences the alert, or every quiet week pages someone."""

    @staticmethod
    def _reasons_after_summary(response) -> list[str]:
        s = writer()
        s.drafter = Chain([response])
        _, dropped = s.write([make_post("a")])
        return [reason for _, reason in dropped]

    @pytest.mark.parametrize(
        "response",
        [
            None,  # the call failed
            {
                "summary": "<p>요약할 수 없습니다.</p>",
                "tags": [],
                "urls": [],
            },  # unusable
            {"tags": [], "urls": []},  # fails SummaryOutput validation
        ],
    )
    def test_summary_failures(self, response):
        [reason] = self._reasons_after_summary(response)
        assert reason.startswith(MODEL_FAILURE_PREFIXES), reason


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

    def _fit(self, summary, answer):
        s = writer()
        s.shortener = (
            answer if isinstance(answer, self._Shortener) else self._Shortener(answer)
        )
        output = SummaryOutput.model_validate({"summary": summary})
        finalized = s._finalize_summary(make_post("a"), output.summary)
        return s, s._fit_length(make_post("a"), output, finalized)

    def test_a_summary_within_tolerance_is_not_sent_back(self):
        s, out = self._fit(BODY, "unused")
        assert s.shortener.calls == [] and out.startswith("<p>")

    def test_an_over_long_summary_is_shortened_once(self):
        short = "<p>" + "줄인 요약 문장입니다. " * 300 + "</p>"
        s, out = self._fit(self.LONG, short)
        assert len(s.shortener.calls) == 1
        assert s.shortener.calls[0]["limit"] == 6000
        assert s.shortener.calls[0]["measured"] > 6600
        # The rewrite aims at the band's middle, with the cut spelled out.
        assert s.shortener.calls[0]["target"] == 5000
        assert s.shortener.calls[0]["cut"] == s.shortener.calls[0]["measured"] - 5000
        assert "줄인 요약" in out

    def test_a_rewrite_still_over_gets_one_more_round_then_ships(self):
        class _Halfway(self._Shortener):
            def invoke(self, inputs):
                self.calls.append(inputs)
                # Each round cuts only part of the excess, as rewrites do.
                return {
                    "summary": "<p>"
                    + "짧아진 문장입니다. " * (650 - 30 * len(self.calls))
                    + "</p>"
                }

        s, out = self._fit(self.LONG, _Halfway(None))
        assert len(s.shortener.calls) == MAX_SHORTENING_ROUNDS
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
    def test_a_failed_or_worse_rewrite_keeps_the_original(self, answer):
        _, out = self._fit(self.LONG, answer)
        assert "측정값과 메커니즘" in out

    def test_a_rewrite_that_drops_every_code_block_keeps_the_original(self):
        """The length check alone would accept a rewrite that met the budget by
        deleting the feature's code."""
        with_code = self.LONG + "<pre><code>client.invoke(model_id)</code></pre>"
        short = "<p>" + "줄인 요약 문장입니다. " * 300 + "</p>"
        _, out = self._fit(with_code, short)
        assert "<pre>" in out and "측정값과 메커니즘" in out

    def test_a_rewrite_that_drops_only_the_setup_code_is_kept(self):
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
        _, out = self._fit(two_blocks, short)
        assert "줄인 요약" in out and "pip install" not in out

    def test_a_rewrite_that_drops_a_table_keeps_the_original(self):
        with_table = self.LONG + "<table><tr><td>p50</td><td>12 ms</td></tr></table>"
        short = "<p>" + "줄인 요약 문장입니다. " * 300 + "</p>"
        _, out = self._fit(with_table, short)
        assert "<table" in out and "측정값과 메커니즘" in out


def test_the_real_shortening_prompt_formats_and_parses():
    """The fakes above skip the prompt; a wrong input key or a stray brace in
    it would only log a warning in production, so format the real one."""
    from langchain_core.messages import AIMessage

    from app.application.llm_batching import HTMLTagOutputParser
    from app.application.prompts.prompts import SummaryLengthPrompt

    seen = {}

    def model(prompt):
        seen["text"] = prompt.to_string()
        return AIMessage(content="<summary><p>shorter</p></summary>")

    s = writer()
    s.shortener = (
        SummaryLengthPrompt.get_prompt()
        | RunnableLambda(model)
        | HTMLTagOutputParser(tag_names=["summary"], required_tags=["summary"])
    )
    assert (
        s._shorten("<p>{literal braces} draft</p>", 7000)["summary"] == "<p>shorter</p>"
    )
    assert str(SUMMARY_MAX_CHARS) in seen["text"] and "7000" in seen["text"]
    assert "{literal braces} draft" in seen["text"]


def test_an_edit_runs_without_thinking_under_its_own_stage():
    """Cutting a finished draft needs no analysis: with thinking on, one shortening call
    cost more output tokens than any summary in prod."""
    models = Models()
    chosen = options(summarization_enable_thinking=True, review_summaries=True)
    SummaryWriter(models, chosen, lambda _url: 0, give_up_at=0)
    assert models.requested["summarization"]["enable_thinking"] is True
    for stage in ("summary-shortening", "summary-review"):
        assert not models.requested[stage].get("enable_thinking")
        assert models.requested[stage]["model_id"] == chosen.summarization_model_id
