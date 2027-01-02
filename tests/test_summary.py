"""The rules of app.domain.summary: cleaning what the model wrote and choosing the
line-up."""

from __future__ import annotations

from datetime import timedelta

import pytest
from bs4 import BeautifulSoup

from app.application.llm_batching import HTMLTagOutputParser
from app.domain.post import Post
from app.domain.summary import (
    SummaryOutput,
    _normalize_tags,
    _normalize_urls,
    _sanitize_html,
    escape_non_markup,
    postprocess_summary,
    select_for_digest,
)
from tests.fakes import make_post


class TestPostprocessSummary:
    def test_terminal_colon_before_markup_becomes_period(self):
        # A sentence-ending syllable + colon at a clause boundary (colon followed
        # by a closing tag) is a mistake and is corrected to a period.
        assert (
            postprocess_summary("<p>이것은 동작합니다:</p>")
            == "<p>이것은 동작합니다.</p>"
        )

    def test_terminal_colon_at_end_of_string_becomes_period(self):
        assert postprocess_summary("문장이 끝납니다:") == "문장이 끝납니다."

    def test_introducing_colon_is_preserved(self):
        # Colon followed by text introduces a list/example and must NOT be
        # rewritten (the bug a blind "다:"->"다." replace used to cause).
        text = "<p>결과는 다음과 같습니다: 첫째, 둘째</p>"
        assert postprocess_summary(text) == text

    def test_ratio_colon_is_preserved(self):
        assert postprocess_summary("비율은 3:1입니다.") == "비율은 3:1입니다."

    def test_block_list_introducing_colon_preserved(self):
        # After markdown, a sentence introducing a BULLETED list renders as
        # "<p>...습니다:</p>\n<ul>...". The colon is at a tag boundary yet still
        # legitimately introduces the list, so it must NOT become a period.
        text = "<p>주요 구성 요소는 다음과 같습니다:</p>\n<ul>\n<li>A</li>\n</ul>"
        assert postprocess_summary(text) == text

    def test_br_list_introducing_colon_preserved(self):
        # Same under nl2br: "습니다:<br>\n<ul>".
        text = "같습니다:<br>\n<ul><li>x</li></ul>"
        assert postprocess_summary(text) == text

    def test_terminal_colon_before_paragraph_still_converted(self):
        # A genuine terminal colon before the NEXT paragraph (not a list) is
        # still corrected to a period.
        assert (
            postprocess_summary("<p>동작합니다:</p>\n<p>다음</p>")
            == "<p>동작합니다.</p>\n<p>다음</p>"
        )

    def test_host_is_not_rewritten(self):
        """Host "normalization" was removed, so a link is passed through intact.

        It rewrote magazine.sebastianraschka -> sebastianraschka across the whole
        document, which turns a working Substack URL into a 404 on the author's own
        site (the two use different path layouts) and also fired on visible prose.
        """
        text = "see https://magazine.sebastianraschka.com/p/x for details"
        assert postprocess_summary(text) == text

    def test_no_change_when_clean(self):
        assert postprocess_summary("<p>clean</p>") == "<p>clean</p>"


class TestNormalizeTags:
    def test_comma_separated_string(self):
        assert _normalize_tags("RAG, Vector DB, Embeddings") == [
            "RAG",
            "Vector DB",
            "Embeddings",
        ]

    def test_list_of_strings(self):
        assert _normalize_tags(["a", "b"]) == ["a", "b"]

    def test_list_with_embedded_commas(self):
        assert _normalize_tags(["a, b", "c"]) == ["a", "b", "c"]

    def test_non_string_ignored(self):
        assert _normalize_tags(123) == []


class TestNormalizeUrls:
    def test_markdown_links_converted_to_anchors(self):
        out = _normalize_urls("[Paper](https://example.com/p), [Repo](https://x.com)")
        assert '<a href="https://example.com/p">Paper</a>' in out
        assert '<a href="https://x.com">Repo</a>' in out

    def test_plain_comma_separated(self):
        # Bare URLs are wrapped in sanitized anchors (consistent with the
        # markdown-link path) rather than rendered as non-clickable text.
        out = _normalize_urls("https://a.com, https://b.com")
        assert out == [
            '<a href="https://a.com">https://a.com</a>',
            '<a href="https://b.com">https://b.com</a>',
        ]

    def test_list_input(self):
        assert _normalize_urls(["https://a.com"]) == [
            '<a href="https://a.com">https://a.com</a>'
        ]

    def test_javascript_scheme_dropped(self):
        # XSS guard: non-allow-listed schemes never reach the rendered output.
        assert _normalize_urls("javascript:alert(1)") == []
        assert _normalize_urls("[Click](javascript:alert(1))") == []
        assert _normalize_urls(['<a href="javascript:alert(1)">x</a>']) == []

    def test_data_and_relative_dropped(self):
        assert _normalize_urls("data:text/html;base64,abcd") == []
        assert _normalize_urls("/relative/path") == []
        assert _normalize_urls("//scheme-relative.com") == []

    def test_existing_anchor_rescheme_checked_and_escaped(self):
        out = _normalize_urls(['<a href="https://ok.com">Safe</a>'])
        assert out == ['<a href="https://ok.com">Safe</a>']


class TestSummaryOutput:
    def test_markdown_summary_converted_to_html(self):
        out = SummaryOutput.model_validate(
            {"summary": "# Heading\n\nSome **bold** text.", "tags": [], "urls": []}
        )
        assert "<h1" in out.summary
        assert "<strong>bold</strong>" in out.summary

    def test_tags_default_when_empty(self):
        out = SummaryOutput.model_validate({"summary": "x", "tags": [], "urls": []})
        assert out.tags == ["uncategorized"]

    def test_tags_deduped_and_capped(self):
        out = SummaryOutput.model_validate(
            {
                "summary": "x",
                "tags": "a, a, b, c, d, e, f, g",
                "urls": [],
            }
        )
        assert len(out.tags) <= 5
        # First-seen order preserved (model lists tags most-relevant-first),
        # duplicates removed, capped at MAX_TAGS.
        assert out.tags == ["a", "b", "c", "d", "e"]

    def test_fenced_code_renders_as_plain_pre_code(self):
        # No class: nothing styles one (pre/code are styled by element), and
        # codehilite's markup changed with whether Pygments was installed.
        out = SummaryOutput.model_validate(
            {"summary": "```python\nprint(1)\n```", "tags": [], "urls": []}
        )
        assert out.summary == "<pre><code>print(1)\n</code></pre>"

    def test_model_classes_on_code_are_dropped(self):
        html = '<pre class="highlight"><code class="language-py">x = 1</code></pre>'
        out = SummaryOutput.model_validate({"summary": html, "tags": [], "urls": []})
        assert out.summary == "<pre><code>x = 1</code></pre>"

    def test_footnote_syntax_leaves_no_dead_links(self):
        # footnotes emitted "#fn:1" links, which fail the scheme check and
        # reached the reader as <a> tags without an href.
        out = SummaryOutput.model_validate(
            {"summary": "Text[^1].\n\n[^1]: The note.", "tags": [], "urls": []}
        )
        assert "<a" not in out.summary

    def test_definition_list_syntax_keeps_its_line_break(self):
        # def_list emitted <dl>, which the sanitizer unwraps: the term and its
        # definition then ran together on one line of bare text.
        out = SummaryOutput.model_validate(
            {"summary": "Term\n: Definition", "tags": [], "urls": []}
        )
        assert out.summary.startswith("<p>Term<br/>")

    def test_summary_image_is_sized_for_the_column(self):
        # Outlook for Windows ignores max-width: the width attribute is what
        # keeps a 2,000px chart inside the 800px column.
        html = (
            '<figure><img src="https://cdn.example.com/chart.png" alt="chart" '
            'width="2369" style="position:fixed"></figure>'
        )
        out = SummaryOutput.model_validate({"summary": html, "tags": [], "urls": []})
        img = BeautifulSoup(out.summary, "html.parser").find("img")
        assert img["width"] == "712"
        assert img["style"] == "width:100%;max-width:712px;height:auto"
        assert img["src"] == "https://cdn.example.com/chart.png"
        assert img["alt"] == "chart"

    def test_an_image_whose_src_was_dropped_is_removed(self):
        html = '<p>x</p><img src="javascript:alert(1)" alt="bad">'
        out = SummaryOutput.model_validate({"summary": html, "tags": [], "urls": []})
        assert "<img" not in out.summary

    def test_script_tag_stripped_from_summary(self):
        out = SummaryOutput.model_validate(
            {
                "summary": "<p>ok</p><script>alert(1)</script>",
                "tags": [],
                "urls": [],
            }
        )
        assert "<script" not in out.summary.lower()
        assert "alert(1)" not in out.summary
        assert "ok" in out.summary

    def test_event_handler_attr_stripped(self):
        out = SummaryOutput.model_validate(
            {"summary": '<p onclick="evil()">text</p>', "tags": [], "urls": []}
        )
        assert "onclick" not in out.summary.lower()
        assert "text" in out.summary

    def test_markdown_table_gets_bordered_class(self):
        # A markdown table (via the `tables` extension) must render with the
        # email-safe presentation class so it isn't borderless in mail clients.
        md = "| Metric | Value |\n| --- | --- |\n| speedup | 5x |"
        out = SummaryOutput.model_validate({"summary": md, "tags": [], "urls": []})
        assert '<table class="table-bordered">' in out.summary

    def test_attributed_table_normalized_to_bordered_class(self):
        # Raw HTML tables the model emits with attributes (border/cellpadding)
        # used to slip past the old literal "<table>" string replace and render
        # unstyled. The sanitizer now forces the class on every table and strips
        # the stray presentational attributes.
        html = '<table border="0" cellpadding="0"><tr><td>a</td></tr></table>'
        out = SummaryOutput.model_validate({"summary": html, "tags": [], "urls": []})
        assert '<table class="table-bordered">' in out.summary
        assert "border=" not in out.summary
        assert "cellpadding" not in out.summary

    def test_javascript_href_stripped_in_summary(self):
        out = SummaryOutput.model_validate(
            {
                "summary": '<p>see <a href="javascript:alert(1)">link</a></p>',
                "tags": [],
                "urls": [],
            }
        )
        assert "javascript:" not in out.summary.lower()
        # The text is preserved; only the unsafe href is removed.
        assert "link" in out.summary

    def test_safe_structural_tags_preserved(self):
        out = SummaryOutput.model_validate(
            {
                "summary": "<h3>Title</h3><p><strong>bold</strong> and <em>em</em></p>",
                "tags": [],
                "urls": [],
            }
        )
        assert "<h3>" in out.summary
        assert "<strong>" in out.summary
        assert "<em>" in out.summary


class TestImageCaptions:
    """Images used to be dropped into the card with no context. The summary now
    wraps each one in a <figure> with a <figcaption>, so the sanitizer has to let
    those two tags through and the provenance guard has to keep working inside
    them."""

    def test_figure_and_figcaption_survive_sanitizing(self):
        from app.domain.summary import SummaryOutput

        out = SummaryOutput.model_validate(
            {
                "summary": (
                    '<figure><img src="https://cdn.example.com/a.png" alt="arch">'
                    "<figcaption>Prefill and decode run on separate pools."
                    "</figcaption></figure>"
                ),
                "tags": [],
                "urls": [],
            }
        )
        assert "<figure>" in out.summary
        assert "Prefill and decode run on separate pools." in out.summary

    def test_an_image_the_parser_resolved_is_kept(self):
        """The source may carry a relative src that only ``Post.images`` holds
        in its absolute form; that is still the article's own image."""
        from app.domain.summary import strip_unsourced_images

        url = "https://blog.example.com/img/arch.png"
        cleaned, dropped = strip_unsourced_images(
            f'<p>Body</p><img src="{url}">',
            source_html='<p>Body</p><img src="/img/arch.png">',
            known_images=[url],
        )
        assert dropped == [] and url in cleaned

    def test_an_image_without_a_src_is_dropped(self):
        from app.domain.summary import strip_unsourced_images

        cleaned, dropped = strip_unsourced_images(
            "<p>Body</p><img alt='x'>", source_html="<p>Body</p>", known_images=[]
        )
        assert dropped == ["(no src)"] and "<img" not in cleaned

    def test_unsourced_image_is_dropped_but_its_caption_context_remains(self):
        """The provenance guard removes the <img>; the surrounding figure/caption
        must not take the rest of the summary down with it."""
        from app.domain.summary import strip_unsourced_images

        cleaned, dropped = strip_unsourced_images(
            '<p>Body</p><figure><img src="https://cdn.example.com/invented.png">'
            "<figcaption>Caption</figcaption></figure>",
            source_html="<p>Body</p>",
            known_images=[],
        )
        assert dropped and "invented.png" not in cleaned
        assert "<p>Body</p>" in cleaned

    def test_the_prompt_asks_for_a_caption(self):
        from app.application.prompts.prompts import SummarizationPrompt

        assert "figcaption" in SummarizationPrompt.human_prompt_template


class TestReferences:
    def test_a_comma_in_a_link_text_does_not_cut_it(self):
        from app.domain.summary import _normalize_urls

        raw = (
            '<a href="https://x.example/a">Scaling, Serving and Tuning</a>, '
            '<a href="https://x.example/b">Guide</a>'
        )
        assert ", ".join(_normalize_urls(raw)) == raw

    def test_the_article_itself_is_not_further_reading(self):
        from app.domain.summary import without_self_links

        link = "https://blog.example/post"
        urls = [
            f'<a href="{link}/?source=rss#top">The post</a>',
            '<a href="https://blog.example/post-two">Another</a>',
        ]
        assert without_self_links(urls, link) == urls[1:]


class TestIsKorean:
    def test_korean_prose_with_english_identifiers(self):
        from app.domain.summary import is_korean

        assert is_korean("PD_BUFFER_SIZE를 8로 두면 prefill 지연이 22% 줄어듭니다.")

    @pytest.mark.parametrize("text", ["Cuts per-token latency by 22-66%.", "   "])
    def test_anything_else(self, text):
        from app.domain.summary import is_korean

        assert not is_korean(text)


def test_the_prompt_states_the_limit_the_code_measures():
    from app.application.prompts.prompts import SummarizationPrompt
    from app.domain.summary import SUMMARY_MAX_CHARS

    assert f"최대 {SUMMARY_MAX_CHARS:,}자" in SummarizationPrompt.human_prompt_template


class TestSanitizerDropsComments:
    def test_outlook_conditional_comment_is_removed(self):
        html = (
            '<p>ok</p><!--[if mso]><a href="javascript:alert(1)">x</a>'
            '<form action="https://evil"></form><![endif]-->'
        )
        cleaned = _sanitize_html(html)
        assert cleaned == "<p>ok</p>"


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
        assert forbidden not in _sanitize_html(html)

    def test_allowed_content_survives(self):
        html = '<p>See <a href="https://ok.example">this</a> and <strong>that</strong>.</p>'
        assert _sanitize_html(html) == html


class TestBackticksBecomeCode:
    """Markdown is not processed inside HTML, so backticks would show verbatim."""

    def test_a_backtick_span_in_prose_becomes_code(self):
        out = postprocess_summary("<p>Set `--tp 2` and `PD_BUFFER` first.</p>")
        assert out == (
            "<p>Set <code>--tp 2</code> and <code>PD_BUFFER</code> first.</p>"
        )

    def test_backticks_inside_a_code_block_are_left_alone(self):
        html = "<pre><code>echo `date`</code></pre>"
        assert postprocess_summary(html) == html

    def test_escaped_text_in_a_span_stays_escaped(self):
        out = postprocess_summary("<p>Check `a &lt; b` here.</p>")
        assert out == "<p>Check <code>a &lt; b</code> here.</p>"


def _line_up(posts, max_posts=None, max_per_source=None, max_per_product=None):
    return select_for_digest(posts, max_posts, max_per_source, max_per_product)


class TestSelectForDigest:
    """Line-up selection: relevance order, and the optional per-source cap."""

    def _scored(self, spec: list[tuple[str, str, float]]) -> list[Post]:
        posts = []
        for title, source, score in spec:
            p = make_post(title, source=source)
            p.score = score
            posts.append(p)
        return posts

    def test_ranked_by_score_descending(self):
        posts = self._scored(
            [("low", "aws", 0.5), ("top", "meta", 0.9), ("mid", "google", 0.7)]
        )
        assert [p.title for p in _line_up(posts)] == ["top", "mid", "low"]

    def test_equal_scores_rank_the_newer_post_first(self):
        posts = self._scored([("older", "aws", 0.7), ("newer", "meta", 0.7)])
        posts[0].published_date -= timedelta(days=2)
        assert [p.title for p in _line_up(posts)] == ["newer", "older"]

    def test_cap_prefers_diverse_sources(self):
        posts = self._scored(
            [
                ("aws1", "aws", 0.90),
                ("aws2", "aws", 0.88),
                ("aws3", "aws", 0.86),
                ("meta1", "meta", 0.80),
            ]
        )
        chosen = [p.title for p in _line_up(posts, max_posts=3, max_per_source=2)]
        # The third AWS post is displaced by the best post from another source.
        assert chosen == ["aws1", "aws2", "meta1"]

    def test_cap_backfills_rather_than_shrinking_the_issue(self):
        """A cap must never reduce how many articles ship — only which ones."""
        posts = self._scored(
            [("aws1", "aws", 0.90), ("aws2", "aws", 0.88), ("aws3", "aws", 0.86)]
        )
        chosen = [p.title for p in _line_up(posts, max_posts=3, max_per_source=1)]
        assert chosen == ["aws1", "aws2", "aws3"]

    def test_backfilled_posts_are_re_ranked_into_score_order(self):
        posts = self._scored(
            [("aws1", "aws", 0.90), ("aws2", "aws", 0.88), ("meta1", "meta", 0.80)]
        )
        # aws2 is backfilled after the capped pass picked aws1 and meta1, but it
        # outranks meta1 and must be listed before it.
        chosen = [p.title for p in _line_up(posts, max_posts=3, max_per_source=1)]
        assert chosen == ["aws1", "aws2", "meta1"]

    def test_no_cap_keeps_pure_score_order(self):
        posts = self._scored(
            [("aws1", "aws", 0.90), ("aws2", "aws", 0.88), ("meta1", "meta", 0.80)]
        )
        assert [p.title for p in _line_up(posts, max_posts=2)] == ["aws1", "aws2"]

    def _with_products(self, spec: list[tuple[str, str, float]]) -> list[Post]:
        posts = self._scored([(t, "aws", score) for t, _, score in spec])
        for post, (_, product, _) in zip(posts, spec, strict=True):
            post.product = product
            # Same publish time, so ties keep the listed order.
            post.published_date = posts[0].published_date
        return posts

    def test_product_cap_spreads_tied_launches_of_one_source(self):
        posts = self._with_products(
            [
                ("runtime", "Amazon Bedrock AgentCore", 0.95),
                ("search", "amazon bedrock agentcore ", 0.95),
                ("trainium", "AWS Trainium", 0.95),
                ("hyperpod", "Amazon SageMaker HyperPod", 0.95),
            ]
        )
        # Names compare case- and whitespace-insensitively.
        chosen = [p.title for p in _line_up(posts, max_posts=3, max_per_product=1)]
        assert chosen == ["runtime", "trainium", "hyperpod"]

    def test_a_post_without_a_product_is_never_capped_by_it(self):
        # Two slots: if "" were one capped bucket, b would give way to c.
        posts = self._with_products(
            [("a", "", 0.95), ("b", "N/A", 0.95), ("c", "Amazon Bedrock", 0.90)]
        )
        assert [p.title for p in _line_up(posts, max_posts=2, max_per_product=1)] == [
            "a",
            "b",
        ]

    def test_product_names_compare_without_case_punctuation_or_vendor(self):
        posts = self._with_products(
            [
                ("a", "Amazon Bedrock AgentCore", 0.95),
                ("b", "Bedrock AgentCore.", 0.95),
                ("c", "AWS Trainium", 0.90),
            ]
        )
        assert [p.title for p in _line_up(posts, max_posts=2, max_per_product=1)] == [
            "a",
            "c",
        ]

    def test_product_cap_backfills_rather_than_shrinking_the_issue(self):
        posts = self._with_products(
            [
                ("a", "Amazon Bedrock", 0.95),
                ("b", "Amazon Bedrock", 0.90),
                ("c", "Amazon Bedrock", 0.85),
            ]
        )
        assert [p.title for p in _line_up(posts, max_posts=3, max_per_product=1)] == [
            "a",
            "b",
            "c",
        ]

    def test_source_and_product_caps_both_apply(self):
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
        assert [
            p.title
            for p in _line_up(posts, max_posts=2, max_per_source=1, max_per_product=1)
        ] == ["aws1", "meta2"]


class TestImpactTieBreak:
    """The rubric's anchors tie often; the filter's impact decides among equal
    scores before recency does."""

    def test_equal_scores_rank_the_bigger_news_first(self):
        newer, bigger, older = (make_post(t) for t in ("newer", "bigger", "older"))
        for post, impact, days in ((newer, 1, 0), (bigger, 3, 2), (older, 2, 3)):
            post.score = 0.95
            post.impact = impact
            post.published_date -= timedelta(days=days)
        assert [p.title for p in _line_up([newer, bigger, older], max_posts=2)] == [
            "bigger",
            "older",
        ]

    def test_impact_never_outranks_a_higher_score(self):
        low, high = make_post("low"), make_post("high")
        low.score, low.impact = 0.90, 3
        high.score, high.impact = 0.95, 1
        assert [p.title for p in _line_up([low, high])] == ["high", "low"]


class TestTextThatLooksLikeATag:
    @pytest.mark.parametrize(
        ("raw", "shown"),
        [
            ("<p>s3://<your-bucket>/a</p>", "s3://<your-bucket>/a"),
            ("<p>n<k일 때 줄고, 아니면 늡니다.</p>", "n<k일 때 줄고, 아니면 늡니다."),
            (
                "<pre><code>Map<String, Integer> m</code></pre>",
                "Map<String, Integer> m",
            ),
            (
                "<p>a < b, 문서는 <https://x.example/a></p>",
                "a < b, 문서는 <https://x.example/a>",
            ),
            ("<section><p>본문</p></section>", "본문"),
            ("<table><caption>표 1</caption></table>", "표 1"),
            ('<picture><source srcset="https://a/b.webp"></picture>', ""),
            ("<p>이미 &lt;escaped&gt;</p>", "이미 <escaped>"),
            ("<p>본문</p></think>", "본문"),
        ],
    )
    def test_it_is_shown(self, raw, shown):
        parser = HTMLTagOutputParser(tag_names=["summary"], required_tags=["summary"])
        answer = parser.parse(f"<summary>{raw}</summary>")
        html = SummaryOutput.model_validate({"summary": answer["summary"]}).summary
        assert BeautifulSoup(html, "html.parser").get_text().strip() == shown

    def test_active_markup_is_still_removed(self):
        raw = '<p>x</p><script>alert(1)</script><p onclick="a()">y</p><iframe></iframe>'
        assert _sanitize_html(escape_non_markup(raw)) == "<p>x</p><p>y</p>"


def test_a_table_cell_without_its_table_cannot_close_the_card():
    html = _sanitize_html("<tr><td>셀</td></tr><table><tr><td>표</td></tr></table>")
    assert html.startswith("셀<table") and html.count("<td") == 1
