"""NewsletterBuilder integration: how the written posts become an issue, through the
real templates."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import ClassVar

import pytest

from app.adapters.rendering import NewsletterBuilder
from app.domain.newsletter import BuildConfiguration
from app.domain.post import Post

LOGOS = {
    "aws": "https://cdn.example.com/aws.png",
    "meta": "https://cdn.example.com/meta.png",
    "google": "https://cdn.example.com/google.png",
    "unknown": "https://cdn.example.com/unknown.png",
}


def _post(title: str, source: str = "aws", **fields) -> Post:
    return Post(
        title=title,
        link=f"https://example.com/{title.replace(' ', '-')}",
        published_date=datetime(2026, 5, 31, tzinfo=UTC),
        source=source,
        summary=fields.pop("summary", f"<h3>📌 개요</h3><p>{'내용 ' * 80}</p>"),
        one_liner=f"{title} 의 핵심 한 줄입니다.",
        score=fields.pop("score", 0.85),
        **fields,
    )


@pytest.fixture
def builder(tmp_path, templates_dir):
    return NewsletterBuilder(tmp_path / "outputs", templates_dir, logos=LOGOS)


def _config(**overrides) -> BuildConfiguration:
    base = {
        "stage": "dev",
        "date_suffix": "2026-06-01",
        "header_title": "Weekly AI Tech Blog Digest",
        "header_description": "desc",
        "header_thumbnail": "https://cdn.example.com/peccy.png",
        "first_section_intro": "안녕 친구들! 난 Peccy야 😎",
        "footer_title": "감사합니다.",
    }
    return BuildConfiguration(**(base | overrides))


class TestCards:
    def test_a_logo_map_without_unknown_still_builds(self, tmp_path, templates_dir):
        # The fallback was looked up eagerly, so a map without "unknown" raised
        # KeyError for EVERY article and the run failed after all its LLM spend.
        builder = NewsletterBuilder(
            tmp_path, templates_dir, logos={"google": "https://x/g.png"}
        )
        path, _ = builder.build([_post("A Post")], _config())
        assert "A Post" in path.read_text(encoding="utf-8")

    def test_the_cards_keep_the_order_of_the_line_up(self, builder):
        # The line-up is already ranked; ordering again by another key would bury
        # the top pick.
        posts = [_post("Lead", score=0.7), _post("Second", score=0.9)]
        path, _ = builder.build(posts, _config())
        html = path.read_text(encoding="utf-8")
        assert html.index(">Lead<") < html.index(">Second<")

    def test_reading_time_is_measured_on_the_summary(self, builder):
        post = _post("A Post", summary="<p>" + "가" * 900 + "</p>")
        path, _ = builder.build([post], _config())
        assert "읽는 시간 2분" in path.read_text(encoding="utf-8")

    def test_filename_carries_stage_date_and_language(self, builder):
        path, _ = builder.build([_post("A Post")], _config(stage="prod"))
        assert path.name == "newsletter-prod-2026-06-01-ko.html"

    def test_no_posts_fails_the_build(self, builder):
        # Rather than mail a header and a footer around nothing.
        with pytest.raises(ValueError, match="empty newsletter"):
            builder.build([], _config())


class TestChromeDefaultsAreReachable:
    """An unset header field must fall back to the renderer's default.

    main.py coerced each config value with ``or ""``, which overrode
    BuildConfiguration's defaults with the empty string — making every entry in
    the declared defaults dead, and turning "no header_title configured"
    into a Header validation error that failed the whole build.
    """

    def test_unset_fields_use_the_declared_defaults(self):
        from app.domain.newsletter import BuildConfiguration

        config = BuildConfiguration(
            stage="dev", date_suffix="2026-08-19", first_section_intro="hi"
        )
        for field in (
            "header_title",
            "header_description",
            "header_thumbnail",
            "footer_title",
        ):
            assert (
                getattr(config, field) == BuildConfiguration.model_fields[field].default
            )
            assert getattr(config, field)

    def test_empty_header_title_is_rejected_not_silently_shipped(self):
        from pydantic import ValidationError

        from app.domain.newsletter import Header

        with pytest.raises(ValidationError):
            Header(title="", description="d", thumbnail="t")

    def test_main_omits_unset_chrome_so_defaults_apply(self, tmp_path, monkeypatch):
        """The pipeline must not pass "" for an unset field."""
        from app.application import pipeline
        from app.domain.newsletter import BuildConfiguration

        captured = {}

        class _Builder:
            def build(self, posts, build_config):
                captured["config"] = build_config
                return tmp_path / "out.html", []

        class _Cfg:
            class resources:
                stage = "dev"

            class newsletter:
                header_title = None
                header_description = None
                header_thumbnail = None
                footer_title = None
                save_articles = False
                convert_to_images = False
                logos: ClassVar[dict[str, str]] = {}

        pipeline._build_newsletter(
            _Builder(),
            [],
            "2026-08-19",
            "intro",
            _Cfg(),
        )
        assert (
            captured["config"].header_title
            == BuildConfiguration.model_fields["header_title"].default
        )
        assert captured["config"].first_section_intro == "intro"
