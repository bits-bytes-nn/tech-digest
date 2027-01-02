"""Tests for the content-sufficiency gate that prevents thin articles from
reaching the summarizer (the 'article too short to write about' bug)."""

from __future__ import annotations

from datetime import UTC, datetime

from app.domain.post import Post
from app.domain.summary import gate_by_content_length


def _post(content: str) -> Post:
    return Post(
        title="t",
        link="https://example.com/x",
        published_date=datetime.now(UTC),
        content=content,
    )


class TestPostTextLength:
    def test_empty_content_is_zero(self):
        assert _post("").text_length() == 0

    def test_strips_html_markup(self):
        # Lots of markup, little visible text.
        html = "<div class='x'><script>var a=1;</script><p>Hi</p></div>"
        assert _post(html).text_length() == len("Hi")

    def test_counts_visible_text_only(self):
        html = "<p>" + "word " * 100 + "</p>"
        # 100 * len("word ") minus trailing space stripped == 499
        assert _post(html).text_length() == 499

    def test_plain_text_counted(self):
        assert _post("hello world").text_length() == len("hello world")

    def test_a_parser_failure_counts_no_text_not_the_markup(
        self, monkeypatch, caplog, propagating_logger
    ):
        """Returning the raw HTML on failure let markup clear the content gate."""
        from app.domain import content

        def broken(*_a, **_k):
            raise RuntimeError("parser blew up")

        monkeypatch.setattr(content, "BeautifulSoup", broken)
        html = "<div class='x'>" + "<span></span>" * 200 + "</div>"
        with caplog.at_level("WARNING"):
            assert _post(html).text_length() == 0
        assert any("parser blew up" in r.getMessage() for r in caplog.records)


class TestContentLengthGate:
    def test_a_thin_post_is_dropped_with_its_reason(self):
        thin, big = _post("<p>too short</p>"), _post("<p>" + "content " * 200 + "</p>")
        kept, [(dropped, reason)] = gate_by_content_length([thin, big], 600)
        assert kept == [big] and dropped is thin
        assert "Insufficient content" in reason

    def test_a_post_without_text_never_passes(self):
        # Filtered on its title alone, it would be summarized from nothing.
        short, empty = _post("<p>x</p>"), _post("")
        kept, [(dropped, _)] = gate_by_content_length([short, empty], 0)
        assert kept == [short] and dropped is empty
