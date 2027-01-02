"""Which of the week's posts ship: the content gate, the relevance filter, the line-up."""

import logging
import re
from typing import Any

from app.application.editorial import EditorialRanker
from app.application.llm_batching import HTMLTagOutputParser, call_all, error_name
from app.application.ports import ChatModelProvider
from app.application.prompts.prompts import FilteringPrompt
from app.domain.content import visible_text
from app.domain.post import Post, product_key
from app.domain.summary import (
    FILTER_FAILED,
    FILTER_UNPARSEABLE,
    SummarizationOptions,
    editorial_candidates,
    gate_by_content_length,
    select_for_digest,
)

logger = logging.getLogger(__name__)

# Output cap for one filter call: a score and a one-line reason, plus room for the
# reasoning some filter models do whether asked or not. Left unset, every call reserves
# the model's full output maximum against the per-minute token quota, and filtering
# sends one call per collected post.
FILTER_MAX_TOKENS: int = 8192


class PostSelector:
    def __init__(
        self,
        models: ChatModelProvider,
        options: SummarizationOptions,
        *,
        min_content_length: int,
        give_up_at: float,
    ) -> None:
        self.options = options
        self.min_content_length = min_content_length
        self.give_up_at = give_up_at
        # No request for thinking: a score and a reason need none, and it makes the
        # scores no steadier.
        self.filter = (
            FilteringPrompt.for_criteria(options.filtering_criteria).get_prompt()
            | models.get_model(
                model_id=options.filtering_model_id,
                temperature=0.0,
                stage="filtering",
                max_tokens=FILTER_MAX_TOKENS,
                effort=options.thinking_effort,
            )
            | HTMLTagOutputParser(
                tag_names=FilteringPrompt.output_variables,
                text_tags=FilteringPrompt.output_variables,
            )
        )
        self.ranker = (
            EditorialRanker(models, options.filtering_model_id)
            if options.editorial_ranking
            else None
        )

    def qualify(self, posts: list[Post]) -> tuple[list[Post], list[tuple[Post, str]]]:
        """The posts good enough for the issue, and the others with the reason."""
        substantive, dropped = gate_by_content_length(posts, self.min_content_length)
        if not substantive:
            return [], dropped
        # The filter scores topic and quality, which live in the prose; the markup
        # would be most of the input (docs/decisions.md).
        included = ", ".join(self.options.included_topics)
        excluded = ", ".join(self.options.excluded_topics)
        answers = call_all(
            self.filter,
            [
                {
                    "post": visible_text(post.content),
                    "original_title": post.title,
                    # Provenance is evidence the text may not state: an Amazon
                    # Science post rarely names Amazon, and scored as off-topic.
                    "source_url": str(post.link),
                    "included_topics": included,
                    "excluded_topics": excluded,
                }
                for post in substantive
            ],
            task="filtering",
            max_concurrency=self.options.max_concurrency,
            give_up_at=self.give_up_at,
        )
        qualified = []
        for post, answer in zip(substantive, answers, strict=True):
            if reason := self._why_out(post, answer):
                dropped.append((post, reason))
            else:
                qualified.append(post)
        return qualified, dropped

    def _why_out(self, post: Post, answer: Any) -> str | None:
        """Record the filter's verdict on ``post``; why it is out, or None if it is in.

        An answer without a score in [0, 1] is a failed call, never a low score: a
        model that declined every post would otherwise read as a quiet week, and an
        "8.5" meant as 0.85 would rank first.
        """
        if isinstance(answer, Exception):
            return f"{FILTER_FAILED} ({error_name(answer)})."
        raw = str(answer.get("score") or "").strip()
        problem = None
        try:
            score = float(raw)
        except ValueError as e:
            problem = (
                f"{FILTER_UNPARSEABLE}: {e}"
                if raw
                else f"{FILTER_FAILED} (no score in model response)."
            )
        else:
            if not 0.0 <= score <= 1.0:
                problem = f"{FILTER_FAILED} (score {score} out of range)."
        if problem:
            logger.error("'%s': %s Response: %s", post.title, problem, answer)
            return problem
        post.score = score
        post.filter_reason = (
            str(answer.get("reason") or "").strip() or "No reason provided."
        )
        product = str(answer.get("product") or "").strip()
        post.product = product if product_key(product) else ""
        post.impact = _impact(answer.get("impact"), post.title)
        passed = score >= self.options.min_score
        # The reason of a pick too: it is audited as often as a rejection.
        logger.info(
            "Post '%s' %s with score %.2f (impact %d, product: %s). Reason: %s",
            post.title,
            "passed filter" if passed else "filtered out",
            score,
            post.impact,
            post.product or "-",
            post.filter_reason,
        )
        return None if passed else post.filter_reason

    def line_up(self, posts: list[Post]) -> list[Post]:
        """The issue's posts in order. Posts tied at the cut are first ordered by the
        editorial ranking, if it is on."""
        chosen = self.refill(posts)
        tied, slots = editorial_candidates(posts, chosen)
        if (
            self.ranker
            and tied
            and self.ranker.rank(tied, self.options.included_topics, slots)
        ):
            return self.refill(posts)
        return chosen

    def refill(self, posts: list[Post]) -> list[Post]:
        """The line-up of ``posts`` by what is already known about them: no model call."""
        return select_for_digest(
            posts,
            self.options.max_posts,
            self.options.max_per_source,
            self.options.max_per_product,
        )


def _impact(value: Any, title: str) -> int:
    """The filter's 1-3 impact, or 0 when it gave none or something else.

    Only a tie-break, so an unreadable value ranks last among equal scores
    rather than failing the post; it is logged, since a format slip on every
    call would otherwise switch the tie-break off unnoticed.
    """
    text = str(value or "").strip()
    if match := re.match(r"([123])\b", text):
        return int(match.group(1))
    if text:
        logger.info("Unreadable filter impact %r for '%s'; using 0.", text, title)
    return 0
