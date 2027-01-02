"""What makes a model-written summary safe and fit to ship, and which posts ship.

The summary HTML is rendered with Jinja ``| safe``, so everything here that
cleans it is a trust boundary. No model call happens in this module: the
``application.write`` hands it the model's answer.
"""

import logging
import re
from collections.abc import Callable, Iterable
from html import escape, unescape
from typing import Any, ClassVar, Literal
from urllib.parse import quote, urlsplit

import markdown
from bs4 import (
    BeautifulSoup,
    CData,
    Comment,
    Declaration,
    Doctype,
    NavigableString,
    ProcessingInstruction,
)
from pydantic import BaseModel, Field, field_validator

from app.domain.constants import (
    DEFAULT_TAGS,
    MAX_TAGS,
    FilteringCriteria,
    LanguageModelId,
)
from app.domain.post import Post, is_safe_url, product_key, relevance_key

logger = logging.getLogger(__name__)

# The most visible characters a summary may have; the prompt states the same number.
# There is no minimum: a short article deserves a short summary.
SUMMARY_MAX_CHARS: int = 6000

# A Korean sentence that ends in a colon instead of a period. Only where the colon
# closes the element (a tag or the end follows), and not where it introduces a list,
# which markdown renders after the closing tag.
KO_TERMINAL_COLON = re.compile(
    r"([다요죠]):(?=\s*(?:<|$))(?!\s*(?:(?:</[^>]+>|<br\s*/?>)\s*)*<[uo]l\b)"
)

_HANGUL = re.compile(r"[가-힣]")


def is_korean(text: str, threshold: float = 0.1) -> bool:
    """Whether ``text`` is Korean prose, by Hangul share of its non-space characters.

    Stored summaries run from 0.41 to 0.89 and an English one is 0. The threshold sits
    far below that, because Korean technical prose may be heavy on identifiers and units.
    """
    dense = [c for c in text if not c.isspace()]
    return bool(dense) and len(_HANGUL.findall(text)) / len(dense) >= threshold


class SummarizerConfig:
    # Not codehilite (its markup depends on whether Pygments is installed, and
    # the Batch image does not ship it), toc (the sanitizer strips the
    # heading ids), footnotes (its in-page "#fn:" links fail the scheme check,
    # leaving <a> tags without an href) or def_list (<dl> is not allow-listed,
    # so a term and its definition were unwrapped onto one line of bare text).
    # attr_list stays only so a "{: .x}" suffix is consumed rather than shown;
    # the sanitizer drops the attributes it sets.
    MARKDOWN_EXTENSIONS: ClassVar[list[str]] = [
        "attr_list",
        "fenced_code",
        "nl2br",
        "sane_lists",
        "tables",
    ]
    # The width a summary image may take: the 800px column less the card gutter
    # (20px a side) and the card padding (24px a side) in main_contents.html.
    # Outlook for Windows ignores max-width, so without a width attribute a
    # 2,000px chart pushed the whole column past the window.
    SUMMARY_IMAGE_WIDTH: ClassVar[int] = 712
    # HTML sanitization allow-list for the model-generated summary, which is
    # rendered with Jinja ``| safe`` (autoescape off). Only these structural and
    # inline tags survive; everything else (notably <script>, <style>, <iframe>,
    # event-handler attributes, javascript: URLs) is stripped. The tag set
    # mirrors what the summarization prompt is instructed to emit.
    ALLOWED_HTML_TAGS: ClassVar[frozenset[str]] = frozenset(
        {
            "a",
            "b",
            "blockquote",
            "br",
            "code",
            "col",
            "colgroup",
            "del",
            "div",
            "em",
            "figcaption",
            "figure",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "hr",
            "i",
            "img",
            "kbd",
            "li",
            "mark",
            "ol",
            "p",
            "pre",
            "s",
            "small",
            "span",
            "strong",
            "sub",
            "sup",
            "table",
            "tbody",
            "td",
            "tfoot",
            "th",
            "thead",
            "tr",
            "u",
            "ul",
        }
    )
    TABLE_PARTS: ClassVar[frozenset[str]] = frozenset(
        {"col", "colgroup", "tbody", "td", "tfoot", "th", "thead", "tr"}
    )
    # Attributes kept per tag; all others are dropped (this removes on*= handlers,
    # style, etc.). href/src additionally pass a scheme check below, and the
    # sanitizer then sets its own class on tables and size on images.
    ALLOWED_HTML_ATTRS: ClassVar[dict[str, frozenset[str]]] = {
        "a": frozenset({"href", "title"}),
        "img": frozenset({"src", "alt", "title"}),
        "td": frozenset({"colspan", "rowspan"}),
        "th": frozenset({"colspan", "rowspan"}),
    }


def _normalize_tags(tags_input: Any) -> list[str]:
    tags = []
    if isinstance(tags_input, str):
        tags = [tag.strip() for tag in tags_input.split(",") if tag.strip()]
    elif isinstance(tags_input, list):
        for item in tags_input:
            if isinstance(item, str):
                tags.extend([tag.strip() for tag in item.split(",") if tag.strip()])
    return tags


_BACKTICK_SPAN = re.compile(r"`([^`\n]+)`")


def _backticks_to_code(summary: str) -> str:
    """Turn Markdown inline code left inside HTML into ``<code>``.

    Markdown is not processed inside raw HTML blocks, so a backtick span the
    model wrote inside a ``<p>`` would reach the reader as literal backticks.
    """
    if "`" not in summary:
        return summary
    soup = BeautifulSoup(summary, "html.parser")
    for text in soup.find_all(string=_BACKTICK_SPAN):
        if text.find_parent(["pre", "code"]):
            continue
        pieces = _BACKTICK_SPAN.split(str(text))
        for i, piece in enumerate(pieces):
            if i % 2:
                code = soup.new_tag("code")
                code.string = piece
                text.insert_before(code)
            elif piece:
                text.insert_before(NavigableString(piece))
        text.extract()
    return str(soup)


def postprocess_summary(summary: str) -> str:
    """Deterministic corrections to the model's summary HTML.

    The Korean terminal colon (see ``KO_TERMINAL_COLON``) and Markdown backtick
    spans, both unambiguously wrong and cheap to detect. Links are not
    rewritten: a host-alias table cannot know a site's URL layout
    (``magazine.sebastianraschka.com/p/x`` resolves where
    ``sebastianraschka.com/p/x`` 404s).
    """
    return _backticks_to_code(KO_TERMINAL_COLON.sub(r"\1.", summary))


def _safe_anchor(url: str, text: str) -> str:
    """Build an <a> tag with both href and text HTML-escaped."""
    return f'<a href="{escape(url.strip(), quote=True)}">{escape(text.strip())}</a>'


def _normalize_urls(urls_input: Any) -> list[str]:
    """Each reference as a sanitized ``<a>``; one without a safe URL is dropped."""
    text = ", ".join(urls_input) if isinstance(urls_input, list) else str(urls_input)
    # Parsed, not split on commas: a link's own text may hold one.
    anchors = BeautifulSoup(text, "html.parser").find_all("a") if "<a" in text else []
    found = [(str(a.get("href", "")), a.get_text(strip=True)) for a in anchors]
    found = found or [(u, d) for d, u in re.findall(r"\[(.*?)]\((.*?)\)", text)]
    found = found or [(item.strip(), "") for item in text.split(",")]
    return [_safe_anchor(url, label or url) for url, label in found if is_safe_url(url)]


def without_self_links(urls: list[str], article_link: str) -> list[str]:
    """``urls`` minus the article itself, which the card's own button opens."""

    def page(url: str) -> tuple[str, str]:
        parts = urlsplit(url)
        return parts.netloc.lower(), parts.path.rstrip("/")

    def href(anchor: str) -> str:
        link = BeautifulSoup(anchor, "html.parser").find("a")
        return str(link.get("href", "")) if link else ""

    return [u for u in urls if page(href(u)) != page(article_link)]


# Prefixes of the filtered-out reasons that mean a model call FAILED, as opposed
# to a verdict on the post. main's "Model Failures" alert matches on these, so
# they are defined once here and every failure reason is built from them, so a
# reworded message cannot silently stop the alert.
FILTER_FAILED = "Filtering failed"
FILTER_UNPARSEABLE = "Filter response unparseable"
SUMMARY_FAILED = "Summarization failed"
SUMMARY_INVALID = "Summary validation failed"
MODEL_FAILURE_PREFIXES: tuple[str, ...] = (
    FILTER_FAILED,
    FILTER_UNPARSEABLE,
    SUMMARY_FAILED,
    SUMMARY_INVALID,
)


_TAG_START = re.compile(r"<(?![!?]|/[A-Za-z])(?:([A-Za-z][A-Za-z0-9_-]*)(?=[\s/>]))?")
# The elements of the HTML standard, and the <font> and <center> that old pages use.
_HTML_TAGS: frozenset[str] = frozenset(
    [
        "a",
        "abbr",
        "address",
        "area",
        "article",
        "aside",
        "audio",
        "b",
        "base",
        "bdi",
        "bdo",
        "blockquote",
        "body",
        "br",
        "button",
        "canvas",
        "caption",
        "center",
        "cite",
        "code",
        "col",
        "colgroup",
        "data",
        "datalist",
        "dd",
        "del",
        "details",
        "dfn",
        "dialog",
        "div",
        "dl",
        "dt",
        "em",
        "embed",
        "fieldset",
        "figcaption",
        "figure",
        "font",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "head",
        "header",
        "hgroup",
        "hr",
        "html",
        "i",
        "iframe",
        "img",
        "input",
        "ins",
        "kbd",
        "label",
        "legend",
        "li",
        "link",
        "main",
        "map",
        "mark",
        "math",
        "menu",
        "meta",
        "meter",
        "nav",
        "noscript",
        "object",
        "ol",
        "optgroup",
        "option",
        "output",
        "p",
        "param",
        "picture",
        "pre",
        "progress",
        "q",
        "rp",
        "rt",
        "ruby",
        "s",
        "samp",
        "script",
        "search",
        "section",
        "select",
        "slot",
        "small",
        "source",
        "span",
        "strong",
        "style",
        "sub",
        "summary",
        "sup",
        "svg",
        "table",
        "tbody",
        "td",
        "template",
        "textarea",
        "tfoot",
        "th",
        "thead",
        "time",
        "title",
        "tr",
        "track",
        "u",
        "ul",
        "var",
        "video",
        "wbr",
    ]
)


def escape_non_markup(text: str, tags: Iterable[str] = ()) -> str:
    """``text`` with every ``<`` that opens neither an HTML element nor one of ``tags``
    escaped.

    A model writes ``s3://<your-bucket>/a`` or ``n<k`` unescaped now and then. Parsed as
    HTML that is an unknown tag, and the sanitizer drops it, or everything up to the
    next ``>``, without a trace. A closing tag hides nothing but
    itself and is left to the parser: models leave a stray ``</think>`` behind.
    """
    markup = _HTML_TAGS | set(tags)

    def keep_or_escape(match: re.Match[str]) -> str:
        name = (match[1] or "").lower()
        return match[0] if name in markup else "&lt;" + match[0][1:]

    return _TAG_START.sub(keep_or_escape, text)


def _sanitize_html(html: str) -> str:
    """Strip disallowed tags/attributes from model-generated summary HTML.

    The summary is rendered with Jinja ``| safe``, so it is a trust boundary:
    the LLM (and, transitively, scraped source content it may echo) must not be
    able to inject <script>, event handlers, or javascript:/data: URLs into the
    outbound email. Unknown tags are unwrapped (their text is kept); disallowed
    attributes and unsafe href/src schemes are removed.
    """
    soup = BeautifulSoup(html, "html.parser")
    # Comments are not tags, so the loop below never saw them — and Outlook
    # renders whatever sits inside a conditional comment (<!--[if mso]>...),
    # links, forms and tracking images included. Nothing the reader should see
    # lives in one, so every such node goes.
    for node in soup.find_all(
        string=lambda text: isinstance(
            text, Comment | CData | Declaration | Doctype | ProcessingInstruction
        )
    ):
        node.extract()
    for tag in list(soup.find_all(True)):
        name = tag.name.lower()
        if name not in SummarizerConfig.ALLOWED_HTML_TAGS:
            # Drop script/style content entirely; otherwise keep inner text.
            if name in ("script", "style"):
                tag.decompose()
            else:
                tag.unwrap()
            continue
        # The card is itself a table cell, which a stray cell would close.
        if name in SummarizerConfig.TABLE_PARTS and not tag.find_parent("table"):
            tag.unwrap()
            continue
        allowed = SummarizerConfig.ALLOWED_HTML_ATTRS.get(name, frozenset())
        for attr in list(tag.attrs):
            if attr.lower() not in allowed:
                del tag[attr]
            elif attr.lower() in ("href", "src") and not is_safe_url(
                str(tag.get(attr, ""))
            ):
                # Allow-listed attribute but unsafe scheme — drop the whole tag's
                # link rather than leave a javascript:/data: payload.
                del tag[attr]
        # Force the presentation class on EVERY table, regardless of how the
        # model emitted it (bare ``<table>`` from markdown, or a ``<table ...>``
        # with attributes in raw HTML).
        if name == "table":
            tag["class"] = "table-bordered"
        # Every image gets the same size: the width attribute for Outlook, and a
        # fluid style so narrower screens scale it down.
        elif name == "img":
            if not tag.get("src"):
                # Its src failed the scheme check: an empty 712px box otherwise.
                tag.decompose()
                continue
            width = SummarizerConfig.SUMMARY_IMAGE_WIDTH
            tag["width"] = str(width)
            tag["style"] = f"width:100%;max-width:{width}px;height:auto"
    return str(soup)


_SPACES = re.compile(r"\s")


def strip_unsourced_images(
    summary_html: str, source_html: str, known_images: list[str]
) -> tuple[str, list[str]]:
    """Remove ``<img>`` tags the source post does not actually contain.

    The model is told to embed only images from the article, but an LLM can
    invent a plausible CDN path — which renders as a broken image (or a stray
    alt string) in the delivered email. Provenance is checked by EXACT evidence,
    never by pattern-guessing the URL: the src must either be one of the images
    our own parser extracted from the post (``Post.images``, already resolved to
    absolute URLs) or appear verbatim in the post HTML the model was given.

    The source is compared with its HTML entities decoded as well as raw: a
    ``srcset`` carries ``...png?w=1200&amp;q=90``, the model correctly writes the
    URL with a plain ``&``, and a raw-only comparison dropped images the article
    really contains (three in one OpenAI post).

    A src that differs from one of ``known_images`` only in which space
    characters it uses is that image, and is restored to the known URL: models
    copy the narrow no-break space in macOS screenshot names ("1.27.14\u202fPM.png")
    as a plain space, which names a file the CDN does not have.

    Returns ``(cleaned_html, dropped_srcs)``.
    """
    if "<img" not in summary_html.lower():
        return summary_html, []
    allowed = set(known_images)
    by_spacing = {_SPACES.sub(" ", url): url for url in known_images}
    decoded_source = unescape(source_html)
    soup = BeautifulSoup(summary_html, "html.parser")
    dropped: list[str] = []
    changed = False
    for img in list(soup.find_all("img")):
        src = str(img.get("src") or "").strip()
        if src and (src in allowed or src in source_html or src in decoded_source):
            continue
        if known := by_spacing.get(_SPACES.sub(" ", src)):
            img["src"] = known
            changed = True
            continue
        dropped.append(src or "(no src)")
        # The whole figure goes: a caption left behind describes nothing.
        (img.find_parent("figure") or img).decompose()
    if not (dropped or changed):
        return summary_html, []
    return str(soup), dropped


# RFC 3986 reserved and unreserved characters plus "%", so an already-encoded
# URL passes through unchanged and only what a URL cannot carry is encoded.
_URL_SAFE_CHARS = ":/?#[]@!$&'()*+,;=%-._~"


def encode_image_srcs(summary_html: str) -> str:
    """Percent-encode the characters a URL cannot carry raw in ``<img src>``.

    Source URLs are used as published, and some contain them: macOS names
    screenshots "...at 1.27.14\u202fPM.png", so AWS blog images carry a narrow
    no-break space. Left raw, email clients and image proxies do not reliably
    encode it themselves and the image renders broken.
    """
    if "<img" not in summary_html.lower():
        return summary_html
    soup = BeautifulSoup(summary_html, "html.parser")
    changed = False
    for img in soup.find_all("img"):
        src = str(img.get("src") or "")
        encoded = quote(src, safe=_URL_SAFE_CHARS)
        if encoded != src:
            img["src"] = encoded
            changed = True
    return str(soup) if changed else summary_html


# Mail clients show an image at most ~800px wide, so a 2x rendition is enough;
# larger files only slow the message.
MAX_IMAGE_CANDIDATE_WIDTH = 1600


def image_candidates(src: str, source_html: str) -> list[str]:
    """Other renditions of the image at ``src`` in the article, best first.

    The article's own markup lists them: ``srcset``/``data-srcset`` with widths,
    ``data-src``, and the ``<source>`` siblings of a ``<picture>``. A rendition no
    wider than ``MAX_IMAGE_CANDIDATE_WIDTH`` comes first, widest first; then the
    larger ones, then those of unknown width.
    """
    soup = BeautifulSoup(source_html, "html.parser")
    found: dict[str, int] = {}
    for img in soup.find_all("img"):
        picture = img.find_parent("picture")
        tags = [img, *(picture.find_all("source") if picture else [])]
        urls: dict[str, int] = {}
        for tag in tags:
            for name in ("srcset", "data-srcset"):
                for part in str(tag.get(name) or "").split(","):
                    bits = part.split()
                    if bits:
                        width = bits[1][:-1] if len(bits) > 1 else ""
                        urls[bits[0]] = int(width) if width.isdigit() else 0
            for name in ("src", "data-src"):
                if value := str(tag.get(name) or ""):
                    urls.setdefault(value, 0)
        if src in urls:
            found.update(urls)
    found.pop(src, None)

    def rank(item: tuple[str, int]) -> tuple[int, int]:
        width = item[1]
        if not width:
            return (2, 0)
        return (0, -width) if width <= MAX_IMAGE_CANDIDATE_WIDTH else (1, width)

    return [url for url, _ in sorted(found.items(), key=rank) if is_safe_url(url)]


def unsourced_urls(urls: list[str], source_html: str) -> list[str]:
    """Reference links whose href does not appear verbatim in the source post.

    Reported (not removed): unlike an image, a slightly-rewritten but real link
    is still useful to the reader, so dropping it would cost more than it saves.
    Surfacing the count makes prompt drift visible in the run log instead of
    silently shipping links the article never contained.
    """
    unsourced = []
    decoded_source = unescape(source_html)
    for anchor in urls:
        href = BeautifulSoup(anchor, "html.parser").find("a")
        url = str(href.get("href", "")) if href else ""
        if url and url not in source_html and url not in decoded_source:
            unsourced.append(url)
    return unsourced


class SummaryOutput(BaseModel):
    summary: str = Field(min_length=1)
    # A single-sentence lede rendered above the sections so the reader can
    # triage a multi-article digest without reading every card.
    one_liner: str = ""
    tags: list[str] = Field(default_factory=list)
    urls: list[str] = Field(default_factory=list)

    @field_validator("one_liner", mode="before")
    @classmethod
    def _clean_one_liner(cls, v: Any) -> str:
        """Reduce the lede to a single line of plain text.

        It is rendered through Jinja's autoescape (NOT ``| safe``), so markup
        here would show up as literal text — strip any the model emitted, and
        collapse newlines so it cannot break the single-line layout.
        """
        if not isinstance(v, str):
            return ""
        text = " ".join(
            BeautifulSoup(v, "html.parser").get_text(separator=" ", strip=True).split()
        )
        # The lede is a sentence; models drop the period about one time in three.
        return f"{text}." if text and text[-1] not in ".!?" else text

    @field_validator("summary", mode="before")
    def _convert_markdown_to_html(cls, v: str) -> str:
        if not isinstance(v, str):
            return v
        try:
            html = markdown.markdown(
                v,
                extensions=SummarizerConfig.MARKDOWN_EXTENSIONS,
                output_format="html5",
            )
            return _sanitize_html(html)
        except Exception as e:
            # Never hand back the raw model output: it is rendered with | safe,
            # and this was the one path from model text to the email that
            # skipped the sanitizer.
            logger.error("Error converting markdown to HTML: %s", e)
            return _sanitize_html(escape(v))

    @field_validator("tags", mode="before")
    def _validate_tags(cls, v: Any) -> list[str]:
        tags = _normalize_tags(v)
        # Keep the model's ordering (it lists tags most-relevant-first) while
        # de-duplicating; alphabetical sorting would drop important tags purely
        # because they sort late. dict.fromkeys preserves first-seen order.
        unique_tags = list(dict.fromkeys(tags))
        return unique_tags[:MAX_TAGS] if unique_tags else list(DEFAULT_TAGS)

    @field_validator("urls", mode="before")
    def _validate_urls(cls, v: Any) -> list[str]:
        return _normalize_urls(v)


class SummarizationOptions(BaseModel):
    """What selecting and summarizing posts can be told to do.

    The ``summarization`` config section (``app.configs.Summarization``) is this plus
    the greeting model, so the section itself is what the services take.
    """

    filtering_criteria: FilteringCriteria = FilteringCriteria.ALL
    included_topics: list[str] = Field(default_factory=list)
    excluded_topics: list[str] = Field(default_factory=list)
    filtering_model_id: LanguageModelId
    summarization_model_id: LanguageModelId
    summarization_enable_thinking: bool = False
    max_concurrency: int = Field(default=10, ge=1)
    min_score: float = Field(default=0.7, ge=0.0, le=1.0)
    max_posts: int | None = Field(default=None, ge=1)
    # Cap on articles from one source, applied after ranking; freed slots are
    # backfilled in rank order, so it changes which posts ship, never how many.
    # Leave unset for a single-vendor digest, where concentration is the point.
    max_per_source: int | None = Field(default=None, ge=1)
    # The same cap per product (the filter names each post's), for a digest whose
    # posts share one source: the rubric's coarse anchors tie often, and without
    # it the newest launches of one busy product could take every slot.
    max_per_product: int | None = Field(default=None, ge=1)
    # When more posts tie at the cut than there are slots, one extra call to the
    # filtering model orders the tied posts against each other; off, ties
    # fall to impact and recency.
    editorial_ranking: bool = False
    # A second pass checks each finished summary against its source: one call per
    # article, on the summarization model.
    review_summaries: bool = False
    # Depth for adaptive-thinking models (output_config.effort) and GPT models
    # (reasoning.effort). None = the model's default. Sent only while thinking is
    # on, except on models that cannot stop thinking.
    thinking_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None


def gate_by_content_length(
    posts: list[Post], minimum: int
) -> tuple[list[Post], list[tuple[Post, str]]]:
    """Split ``posts`` into those with enough visible text to summarize well and
    the dropped ones, each with the reason the run report shows.

    A thin post would only produce an empty or invented summary.
    """
    substantive: list[Post] = []
    dropped: list[tuple[Post, str]] = []
    for post in posts:
        length = post.text_length()
        if length >= max(minimum, 1):
            substantive.append(post)
        else:
            reason = (
                f"Insufficient content: {length} visible chars "
                f"(minimum {minimum}). Skipped before summarization."
            )
            dropped.append((post, reason))
            logger.info(
                "Post '%s' dropped: %d visible chars < %d minimum.",
                post.title,
                length,
                minimum,
            )
    logger.info(
        "Content-length gate: %d/%d posts have sufficient content.",
        len(substantive),
        len(posts),
    )
    return substantive, dropped


def select_for_digest(
    posts: list[Post],
    max_posts: int | None,
    max_per_source: int | None,
    max_per_product: int | None = None,
) -> list[Post]:
    """Rank by relevance and pick the issue's line-up.

    Ordering is ``relevance_key``: score, then the filter's impact, then
    recency, so the rubric's frequent ties go to the bigger news and the same
    inputs always yield the same issue.

    ``max_per_source`` and ``max_per_product`` cap how many picks share a source
    or a product (a post the filter named no product for is never capped by
    it). The caps apply in a first pass and any remaining slots are then
    BACKFILLED from the leftovers in rank order. A cap that shrank the digest
    would trade a real loss (fewer articles) for a cosmetic gain, so a cap only
    ever changes *which* posts fill the slots, never *how many*.
    """
    ranked = sorted(posts, key=relevance_key, reverse=True)
    limit = max_posts or len(ranked)
    caps = [
        (cap, key)
        for cap, key in (
            (max_per_source, lambda p: p.source),
            (max_per_product, lambda p: product_key(p.product)),
        )
        if cap
    ]

    if caps:
        counts: list[dict[str, int]] = [{} for _ in caps]
        selected: list[Post] = []
        overflow: list[Post] = []
        for post in ranked:
            if len(selected) >= limit:
                break
            keys = [key(post) for _, key in caps]
            if all(
                not k or seen.get(k, 0) < cap
                for (cap, _), k, seen in zip(caps, keys, counts, strict=True)
            ):
                for k, seen in zip(keys, counts, strict=True):
                    if k:
                        seen[k] = seen.get(k, 0) + 1
                selected.append(post)
            else:
                overflow.append(post)
        if len(selected) < limit and overflow:
            backfilled = overflow[: limit - len(selected)]
            logger.info(
                "Diversity caps left %d slot(s) unfilled; backfilling in rank "
                "order: %s",
                len(backfilled),
                [p.title for p in backfilled],
            )
            selected.extend(backfilled)
            # Re-rank so the backfilled posts sit in relevance order rather
            # than being appended after lower-scoring capped picks.
            selected.sort(key=relevance_key, reverse=True)
        ranked = selected
    elif len(ranked) > limit:
        ranked = ranked[:limit]

    if len(posts) > len(ranked):
        logger.info(
            "Selected top %d of %d posts for the digest%s.",
            len(ranked),
            len(posts),
            "".join(
                f" (max {cap} per {name})"
                for cap, name in (
                    (max_per_source, "source"),
                    (max_per_product, "product"),
                )
                if cap
            ),
        )
    logger.info(
        "Digest line-up (relevance order): %s",
        [
            f"{p.source}:{p.title} ({p.score:.2f}, impact {p.impact}"
            f"{', ' + p.product if p.product else ''})"
            for p in ranked
        ],
    )
    return ranked


def editorial_candidates(
    posts: list[Post], selected: list[Post]
) -> tuple[list[Post], int]:
    """The posts an editorial ranking must order and how many of them get a
    slot, or ``([], 0)`` when no ranking can change the line-up.

    ``selected`` is the line-up chosen without one. The ranking breaks ties of
    score and impact only, so the one group it can change is the score and
    impact of the lowest pick, and only when some of that group were left out.
    Returned in rank order.
    """
    if not selected:
        return [], 0
    last = min(selected, key=relevance_key)
    group = sorted(
        (p for p in posts if (p.score, p.impact) == (last.score, last.impact)),
        key=relevance_key,
        reverse=True,
    )
    chosen = {p.link for p in selected}
    slots = sum(p.link in chosen for p in group)
    return (group, slots) if len(group) > slots else ([], 0)


def review_overreach(
    before: str,
    after: str,
    length: Callable[[str], int],
    length_range: tuple[float, float],
) -> str | None:
    """Why a reviewed summary is a rewrite rather than a correction, or None.

    A review deletes or rephrases sentences, may delete a section its checklist
    empties (an unmeasured 📊, a 🔮 without stated plans) and may move content
    between sections. It never adds or renames a section, loses code, a table
    or an image except one inside a section it deleted, and stays within
    ``length_range`` of the draft's length.
    """
    kept_before = _sections(before)
    kept_after = _sections(after)
    if unknown := [h for h in kept_after if h not in kept_before]:
        return f"new or renamed section(s) {unknown}"
    dropped = [h for h in kept_before if h not in kept_after]
    if len(dropped) > MAX_REVIEW_DROPPED_SECTIONS:
        return f"{len(dropped)} sections deleted"
    for tag in STRUCTURAL_TAGS:
        had = sum(_count(html, tag) for html in kept_before.values())
        has = sum(_count(html, tag) for html in kept_after.values())
        in_dropped = sum(_count(kept_before[h], tag) for h in dropped)
        if not had - in_dropped <= has <= had:
            return f"<{tag}> count {had} -> {has}"
    low, high = length_range
    ratio = length(after) / max(length(before), 1)
    if not low <= ratio <= high:
        return f"length ratio {ratio:.2f}"
    return None


# The checklist can empty two sections (📊 and 🔮); more is a rewrite.
MAX_REVIEW_DROPPED_SECTIONS = 2


# Elements a review keeps unless it deletes their section: code, a table, a figure.
STRUCTURAL_TAGS: tuple[str, ...] = ("pre", "table", "img")


def shortening_lost(before: str, after: str) -> str | None:
    """What a shortening removed that its prompt says to keep, or None.

    The shortening prompt keeps every table and the code that shows the feature,
    and deletes setup-only code blocks first; images it does not mention. So
    every table must survive and, if the draft had code, at least one block. The
    length check alone accepted a rewrite that met the budget by deleting them.
    """
    had, has = _count(before, "table"), _count(after, "table")
    if has < had:
        return f"<table> {had} -> {has}"
    if _count(before, "pre") and not _count(after, "pre"):
        return "every code block"
    return None


def _count(html: str, tag: str) -> int:
    return len(BeautifulSoup(html, "html.parser").find_all(tag))


def _sections(html: str) -> dict[str, str]:
    """The summary's HTML by section heading ("" for anything before the first)."""
    soup = BeautifulSoup(html, "html.parser")
    sections: dict[str, list[str]] = {"": []}
    current = ""
    for node in soup.contents:
        if getattr(node, "name", None) == "h3":
            current = node.get_text(strip=True)
            sections.setdefault(current, [])
        else:
            sections[current].append(str(node))
    return {h: "".join(parts) for h, parts in sections.items() if h or parts}
