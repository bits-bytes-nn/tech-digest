"""One finished summary per post: written, checked against its source, cut to length."""

import functools
import logging
import time
from collections.abc import Callable
from typing import Any

from bs4 import BeautifulSoup
from langchain_classic.output_parsers import OutputFixingParser
from langchain_core.runnables import Runnable

from app.application.llm_batching import HTMLTagOutputParser, call_all, error_name
from app.application.ports import ChatModelProvider, ImageProbe
from app.application.prompts.prompts import (
    BasePrompt,
    SummarizationPrompt,
    SummaryLengthPrompt,
    SummaryReviewPrompt,
)
from app.domain.constants import LanguageModelId
from app.domain.content import content_html, visible_text
from app.domain.post import Post
from app.domain.summary import (
    SUMMARY_FAILED,
    SUMMARY_INVALID,
    SUMMARY_MAX_CHARS,
    SummarizationOptions,
    SummarizerConfig,
    SummaryOutput,
    encode_image_srcs,
    image_candidates,
    is_korean,
    postprocess_summary,
    review_overreach,
    shortening_lost,
    strip_unsourced_images,
    unsourced_urls,
    without_self_links,
)

logger = logging.getLogger(__name__)

# The model that repairs a malformed answer.
FIXING_MODEL_ID: LanguageModelId = LanguageModelId.CLAUDE_V5_5_HAIKU

# Summary tags read as plain text. Not one_liner: _clean_one_liner already decodes it
# once, and a second decode turned "List&lt;String&gt;" into "List" on the card.
SUMMARY_TEXT_TAGS: list[str] = ["tags"]

# A refusal, a "too short to summarize" reply or a repair that wrapped either of them in
# tags is a sentence or two; the gate lets no article under 600 characters through, so
# even a terse summary is longer than this.
MIN_SUMMARY_CHARS: int = 400

# A correction barely changes the length (0.98-1.02 over 23 articles); past this range
# the answer is a rewrite.
REVIEW_LENGTH_RANGE: tuple[float, float] = (0.8, 1.1)

# How far past SUMMARY_MAX_CHARS a summary may run before it is sent back to be cut, and
# the length the cut aims for: well below the limit, because a rewrite usually cuts less
# than it is asked to. Each round is one call.
LENGTH_TOLERANCE: float = 1.1
LENGTH_TARGET: int = 5000
MAX_SHORTENING_ROUNDS: int = 2

# Total time one summary may spend checking its images. Past it, the images not
# yet proven to load are dropped rather than shipped unchecked.
IMAGE_PROBE_BUDGET_SECONDS = 120


def _drop_unrenderable_images(
    summary_html: str,
    source_html: str,
    is_renderable: ImageProbe,
    budget_seconds: float = IMAGE_PROBE_BUDGET_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[str, list[str]]:
    """Keep only images a mail client will display, sized to their own width.

    Outlook for Windows shows a WebP image's alt text instead, so the alt text
    and the caption ran together as one odd sentence ("Massive Text Embedding
    Benchmark (Code)코드 검색 부문 ... 차트입니다"). An image that fails is
    swapped for another rendition the article lists (NVIDIA serves WebP as the
    main file and PNG in its srcset); with none, its figure goes. A kept image
    narrower than the column keeps its own width instead of being stretched to
    it. Returns ``(cleaned_html, dropped_srcs)``.
    """
    if "<img" not in summary_html.lower():
        return summary_html, []
    deadline = clock() + budget_seconds
    soup = BeautifulSoup(summary_html, "html.parser")
    dropped: list[str] = []
    changed = False
    for img in list(soup.find_all("img")):
        src = str(img.get("src") or "")
        chosen, width = None, 0
        for candidate in [src, *image_candidates(src, source_html)]:
            if clock() >= deadline:
                break
            if (probed := is_renderable(candidate)) is not None:
                chosen, width = candidate, probed
                break
        if chosen is None:
            dropped.append(src)
            (img.find_parent("figure") or img).decompose()
            continue
        if chosen != src:
            img["src"] = chosen
            changed = True
        if 0 < width < SummarizerConfig.SUMMARY_IMAGE_WIDTH:
            img["width"] = str(width)
            img["style"] = "max-width:100%;height:auto"
            changed = True
    return (str(soup), dropped) if (dropped or changed) else (summary_html, [])


class SummaryWriter:
    def __init__(
        self,
        models: ChatModelProvider,
        options: SummarizationOptions,
        image_probe: ImageProbe,
        *,
        give_up_at: float,
    ) -> None:
        self.options = options
        # Cached per run: a shortened rewrite probes the same images again.
        self.image_probe = functools.cache(image_probe)
        self.give_up_at = give_up_at
        # required_tags makes the parser raise on a malformed answer, so the fixing
        # model repairs it; otherwise a missing summary would pass through.
        self.drafter: Runnable = (
            SummarizationPrompt.get_prompt()
            | models.get_model(
                model_id=options.summarization_model_id,
                temperature=0.0,
                stage="summarization",
                enable_thinking=options.summarization_enable_thinking,
                effort=options.thinking_effort,
            )
            | OutputFixingParser.from_llm(
                llm=models.get_model(
                    model_id=FIXING_MODEL_ID, temperature=0.0, stage="output-fixing"
                ),
                parser=HTMLTagOutputParser(
                    tag_names=SummarizationPrompt.output_variables,
                    required_tags=["summary"],
                    text_tags=SUMMARY_TEXT_TAGS,
                ),
            )
        )

        def editor(prompt: type[BasePrompt], stage: str) -> Runnable:
            """An edit of a finished draft: the same model, no request for thinking, and
            its own stage, which keeps its tokens apart in the usage log."""
            return (
                prompt.get_prompt()
                | models.get_model(
                    model_id=options.summarization_model_id,
                    temperature=0.0,
                    stage=stage,
                )
                | HTMLTagOutputParser(tag_names=["summary"], required_tags=["summary"])
            )

        self.shortener = editor(SummaryLengthPrompt, "summary-shortening")
        self.reviewer = (
            editor(SummaryReviewPrompt, "summary-review")
            if options.review_summaries
            else None
        )

    def write(self, posts: list[Post]) -> tuple[list[Post], list[tuple[Post, str]]]:
        """Summarize ``posts`` in place: those that now have a summary, and the others
        with the reason. Text already in ``post.summary`` is no sign of success."""
        if not posts:
            return [], []
        # Site furniture is stripped but the markup is kept: the summary needs the code
        # blocks, tables and image URLs that live in it.
        answers = call_all(
            self.drafter,
            [{"post": content_html(post.content)} for post in posts],
            task="summarization",
            max_concurrency=self.options.max_concurrency,
            give_up_at=self.give_up_at,
        )
        written, dropped = [], []
        for post, answer in zip(posts, answers, strict=True):
            if problem := self._finish(post, answer):
                logger.error("No summary for '%s': %s", post.title, problem)
                dropped.append((post, problem))
            else:
                written.append(post)
        return written, dropped

    def _finish(self, post: Post, answer: Any) -> str | None:
        """Turn the model's answer into ``post``'s summary; why it cannot be, or None."""
        if isinstance(answer, Exception):
            return f"{SUMMARY_FAILED} ({error_name(answer)})."
        try:
            output = SummaryOutput.model_validate(answer)
            finalized = self._finalize_summary(post, output.summary)
            if problem := _unusable_summary(finalized):
                return f"{SUMMARY_FAILED} ({problem})."
            output, finalized = self._review(post, output, finalized)
            summary = self._fit_length(post, output, finalized)
            urls = without_self_links(output.urls, str(post.link))
        except Exception as e:
            # One post's unreadable answer must not lose the others.
            logger.warning("Unreadable answer for '%s': %s", post.title, answer)
            return f"{SUMMARY_INVALID}: {e}"
        post.summary, post.one_liner = summary, output.one_liner
        post.tags, post.urls = output.tags, urls
        if unsourced := unsourced_urls(urls, post.content):
            logger.warning(
                "%d reference link(s) for '%s' are not present in the source article "
                "(kept, but verify): %s",
                len(unsourced),
                post.title,
                unsourced,
            )
        return None

    def _review(
        self, post: Post, output: SummaryOutput, finalized: str
    ) -> tuple[SummaryOutput, str]:
        """The summary after one check against its source, or as it was.

        The review may delete and rephrase sentences, and drop a section left
        empty. A result that lost a code block, table or image, gained a section,
        or changed length past ``REVIEW_LENGTH_RANGE`` is a rewrite, not a
        review, and is discarded, as is any failure: the draft already passed
        every check that can lose the card.
        """
        if self.reviewer is None:
            return output, finalized
        try:
            answer = self.reviewer.invoke(
                {
                    "summary": output.summary,
                    "post": content_html(post.content),
                }
            )
            reviewed = output.model_copy(
                update={
                    "summary": SummaryOutput.model_validate(
                        {"summary": answer["summary"]}
                    ).summary
                }
            )
            checked = self._finalize_summary(post, reviewed.summary)
        except Exception as e:
            logger.warning(
                "Review of '%s' failed (%s); keeping the draft.", post.title, e
            )
            return output, finalized
        if problem := _unusable_summary(checked) or review_overreach(
            finalized, checked, _length, REVIEW_LENGTH_RANGE
        ):
            logger.warning(
                "Review of '%s' discarded (%s); keeping the draft.", post.title, problem
            )
            return output, finalized
        logger.info(
            "Summary of '%s' reviewed: %d -> %d.",
            post.title,
            _length(finalized),
            _length(checked),
        )
        return reviewed, checked

    # No transport retries: shortening is cosmetic, and retrying it could push
    # the run past the Batch attempt timeout, which loses the whole issue.
    def _shorten(self, summary_html: str, measured: int) -> dict[str, Any]:
        return self.shortener.invoke(
            {
                "summary": summary_html,
                "measured": measured,
                "limit": SUMMARY_MAX_CHARS,
                "target": LENGTH_TARGET,
                "cut": measured - LENGTH_TARGET,
            }
        )

    def _fit_length(self, post: Post, output: SummaryOutput, finalized: str) -> str:
        """``finalized``, or a shortened rewrite if it runs well past the budget.

        A rewrite is kept only if it is usable and shorter, and a second round
        runs only while it is still over; any failure keeps the best version so
        far, since a long summary is a flaw and a lost one is not.
        """
        limit = SUMMARY_MAX_CHARS
        best, best_html = _length(finalized), finalized
        draft = output.summary
        for _ in range(MAX_SHORTENING_ROUNDS):
            if best <= limit * LENGTH_TOLERANCE:
                break
            previous_draft = draft
            try:
                draft = SummaryOutput.model_validate(
                    {"summary": self._shorten(draft, best)["summary"]}
                ).summary
                shortened = self._finalize_summary(post, draft)
            except Exception as e:
                logger.warning(
                    "Shortening the %d-unit summary of '%s' failed (%s); keeping it.",
                    best,
                    post.title,
                    e,
                )
                break
            revised_length = _length(shortened)
            # Compared on the model's drafts, before finalization re-checks
            # images over the network.
            if lost := shortening_lost(previous_draft, draft):
                logger.warning(
                    "Shortened summary of '%s' dropped %s; keeping the previous "
                    "version.",
                    post.title,
                    lost,
                )
                break
            if _unusable_summary(shortened) or revised_length >= best:
                logger.warning(
                    "Shortened summary of '%s' is not usable or not shorter "
                    "(%d -> %d); keeping the previous version.",
                    post.title,
                    best,
                    revised_length,
                )
                break
            logger.info(
                "Summary of '%s' shortened from %d to %d (limit %d).",
                post.title,
                best,
                revised_length,
                limit,
            )
            best, best_html = revised_length, shortened
        if best > limit * LENGTH_TOLERANCE:
            logger.warning(
                "Summary of '%s' ships at %d, over the %d limit.",
                post.title,
                best,
                limit,
            )
        return best_html

    def _finalize_summary(self, post: Post, summary_html: str) -> str:
        cleaned, dropped = strip_unsourced_images(
            summary_html, post.content, post.images
        )
        if dropped:
            logger.warning(
                "Dropped %d image(s) from the summary of '%s' — not found in the "
                "source article (would have rendered broken): %s",
                len(dropped),
                post.title,
                dropped,
            )
        cleaned, unrenderable = _drop_unrenderable_images(
            cleaned, post.content, self.image_probe
        )
        if unrenderable:
            logger.warning(
                "Dropped %d image(s) from the summary of '%s' — not a type mail "
                "clients display, or not loadable: %s",
                len(unrenderable),
                post.title,
                unrenderable,
            )
        return postprocess_summary(encode_image_srcs(cleaned))


def _length(summary_html: str) -> int:
    return len(visible_text(summary_html))


def _unusable_summary(summary_html: str) -> str | None:
    """Why this summary must not ship, or None if it may.

    The output parser only checks that a ``<summary>`` tag exists. Without
    this, a refused or empty answer that the repair model wrapped in tags
    was published as an article card.
    """
    text = visible_text(summary_html)
    if len(text) < MIN_SUMMARY_CHARS:
        return f"{len(text)} visible chars, below {MIN_SUMMARY_CHARS}"
    return None if is_korean(text) else "not written in Korean"
