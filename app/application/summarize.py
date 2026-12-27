import functools
import logging
import re
import time
from collections.abc import Callable
from typing import Any, ClassVar

from bs4 import BeautifulSoup
from langchain_classic.output_parsers import OutputFixingParser
from langchain_core.runnables import Runnable
from pydantic import Field

from app.application.editorial import EditorialRanker
from app.application.llm_batching import (
    BatchProcessor,
    HTMLTagOutputParser,
    measure_execution_time,
)
from app.application.ports import ChatModelProvider, ImageProbe
from app.application.prompts.prompts import (
    FilteringPrompt,
    SummarizationPrompt,
    SummaryLengthPrompt,
    SummaryReviewPrompt,
)
from app.domain.constants import Language, LanguageModelId
from app.domain.content import content_html, visible_text
from app.domain.eval_metrics import is_anchor
from app.domain.post import Post, product_key
from app.domain.quality_metrics import EN_LENGTH_BAND, KO_LENGTH_BAND, is_korean
from app.domain.summary import (
    FILTER_FAILED,
    FILTER_UNPARSEABLE,
    SUMMARY_FAILED,
    SUMMARY_INVALID,
    SummarizationOptions,
    SummarizerConfig,
    SummaryOutput,
    editorial_candidates,
    encode_image_srcs,
    gate_by_content_length,
    image_candidates,
    postprocess_summary,
    review_overreach,
    select_for_digest,
    shortening_lost,
    strip_unsourced_images,
    unsourced_urls,
)

logger = logging.getLogger(__name__)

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


class SummarizerSettings(SummarizationOptions):
    """Everything the Summarizer needs, as one validated object.

    The composition root builds it from config
    (``model_validate(cfg.summarization.model_dump() | {...})``), adding the
    values only the run knows: the issue's language and the content gate.
    """

    # The output-repair model. Not a config key; scripts/put_inference_profiles.py
    # reads this default so the profile it provisions matches the model used.
    fixing_model_id: LanguageModelId = LanguageModelId.CLAUDE_V5_5_HAIKU
    language: Language = Language.KO
    min_content_length: int = Field(default=600, ge=0)


class Summarizer:
    def __init__(
        self,
        models: ChatModelProvider,
        settings: SummarizerSettings,
        image_probe: ImageProbe,
    ) -> None:
        self.settings = settings
        # Cached per run: a shortened rewrite probes the same images again.
        self.image_probe = functools.cache(image_probe)
        self.language = settings.language
        self.filtered_out_posts: list[tuple[Post, str]] = []
        self.batch_processor = BatchProcessor(
            max_concurrency=settings.max_concurrency,
            batch_size=settings.max_concurrency,
        )
        self.llm_factory = models
        self.filter = self._create_filter(
            settings.filtering_model_id,
            settings.filtering_enable_thinking,
            thinking_budget_tokens=settings.filtering_thinking_budget_tokens,
        )
        self.summarizer = self._create_summarizer(
            settings.summarization_model_id,
            settings.fixing_model_id,
            settings.summarization_enable_thinking,
            thinking_budget_tokens=settings.summarization_thinking_budget_tokens,
            max_tokens=settings.summarization_max_tokens,
        )
        self.ranker = (
            EditorialRanker(models, settings.filtering_model_id)
            if settings.editorial_ranking
            else None
        )

    # Output cap for one filter call: a score and a one-line reason, plus room for
    # the reasoning some filter models do whether asked or not. Left unset, every
    # call reserves the model's full output maximum against the per-minute token
    # quota, and filtering sends one call per collected post.
    FILTER_MAX_TOKENS: ClassVar[int] = 8192

    def _create_filter(
        self,
        model_id: LanguageModelId,
        use_thinking: bool = False,
        thinking_budget_tokens: int | None = None,
    ) -> Runnable:
        model_info = self.llm_factory.get_model_info(model_id)
        if not model_info:
            raise ValueError(f"Invalid model ID: '{model_id}'")
        if use_thinking and model_info.supports_thinking:
            # Extended thinking forces temperature=1.0 (Anthropic API rule), so
            # the 0.00-1.00 rubric scores become non-deterministic: the same
            # post may fall either side of min_score across runs, making the
            # score-ranked top-N cut unstable. Acceptable if you want deeper
            # reasoning, but be aware inclusion is no longer reproducible.
            # Models without sampling controls are non-deterministic with or
            # without this switch (and Opus 5.5, the 5.6 models and Fable think either way), so
            # the temperature claim would be false for them.
            if model_info.supports_sampling_params:
                logger.warning(
                    "Filtering has thinking enabled: scores are sampled at "
                    "temperature=1.0 and are NOT deterministic across runs."
                )
            else:
                logger.warning(
                    "Filtering has thinking enabled on a model without sampling "
                    "controls: scores are NOT deterministic across runs."
                )
        filtering_llm = self.llm_factory.get_model(
            model_id=model_id,
            temperature=0.0,
            stage="filtering",
            max_tokens=self.FILTER_MAX_TOKENS,
            enable_thinking=use_thinking,
            thinking_budget_tokens=thinking_budget_tokens,
            effort=self.settings.thinking_effort,
        )
        # The large, static filtering rubric is sent on every post — cache it as
        # a system prefix so only the per-post content is billed at full rate.
        # The cache marker differs by backend, so tell the prompt which one runs.
        prompt = FilteringPrompt.for_criteria(
            self.settings.filtering_criteria
        ).get_prompt(
            enable_prompt_cache=model_info.supports_prompt_caching,
            use_converse=self.llm_factory.is_converse(filtering_llm),
        )
        return (
            prompt
            | filtering_llm
            | HTMLTagOutputParser(
                tag_names=FilteringPrompt.output_variables,
                text_tags=FilteringPrompt.output_variables,
            )
        )

    def _cache_can_hit(self) -> bool:
        """Whether caching the summarization prefix can ever pay for itself.

        A cache entry is only written when a response completes, so every request
        in a concurrent wave starts against a cold cache. The summarization batch
        is bounded by ``max_posts`` and runs ``max_concurrency`` at a time, so when
        the whole batch fits in one wave *every* call misses — and the digest is
        weekly, far beyond the entry lifetime, so nothing survives to the next run
        either. Writing costs 1.25x the normal input rate, which made caching a
        pure surcharge in that configuration.

        This is measured, not predicted: across 24 real summarization calls the
        usage logger recorded ``cache_read=0`` on every one, with a
        ``cache_write`` on every one. Filtering is not gated by this: it scores
        every collected post in several waves, so later waves can hit (on models
        that accept a cache point at all).
        """
        max_posts = self.settings.max_posts
        # None means "no cap", so the batch is however many posts survived
        # filtering — routinely more than one wave, and caching helps.
        return max_posts is None or max_posts > self.settings.max_concurrency

    def _create_summarizer(
        self,
        model_id: LanguageModelId,
        fixing_model_id: LanguageModelId,
        use_thinking: bool = False,
        thinking_budget_tokens: int | None = None,
        max_tokens: int | None = None,
    ):
        model_info = self.llm_factory.get_model_info(model_id)
        if not model_info:
            raise ValueError(f"Invalid model ID: '{model_id}'")
        fixing_llm = self.llm_factory.get_model(
            model_id=LanguageModelId(fixing_model_id),
            temperature=0.0,
            stage="output-fixing",
        )
        # required_tags=["summary"] makes the parser raise on empty/malformed
        # output so OutputFixingParser actually invokes the fixing model to
        # repair it — otherwise a missing summary would silently pass through.
        output_parser = OutputFixingParser.from_llm(
            llm=fixing_llm,
            parser=HTMLTagOutputParser(
                tag_names=SummarizationPrompt.output_variables,
                required_tags=["summary"],
                text_tags=self.SUMMARY_TEXT_TAGS,
            ),
        )
        summarization_llm = self.llm_factory.get_model(
            model_id=model_id,
            temperature=0.0,
            stage="summarization",
            enable_thinking=use_thinking,
            thinking_budget_tokens=thinking_budget_tokens,
            max_tokens=max_tokens,
            effort=self.settings.thinking_effort,
        )
        # Cache the static analysis instructions as a system prefix — but only
        # when a later call can actually READ what an earlier one wrote.
        prompt = SummarizationPrompt.for_language(self.language).get_prompt(
            enable_prompt_cache=model_info.supports_prompt_caching
            and self._cache_can_hit(),
            use_converse=self.llm_factory.is_converse(summarization_llm),
        )
        # Same model, no thinking: cutting a finished draft to length needs no
        # analysis, and with thinking on, one shortening call produced 11,643 and
        # 15,751 output tokens in two prod runs — more than any summary. Sonnet 5.6
        # has no off switch and thinks here at its default effort. Its own
        # stage keeps those tokens apart from summarization's in the usage log.
        shortening_llm = self.llm_factory.get_model(
            model_id=model_id,
            temperature=0.0,
            stage="summary-shortening",
            enable_thinking=False,
            max_tokens=max_tokens,
        )
        self.shortener = (
            SummaryLengthPrompt.for_language(self.language).get_prompt()
            | shortening_llm
            | HTMLTagOutputParser(tag_names=["summary"], required_tags=["summary"])
        )
        # The checklist review edits a finished draft like the shortener does,
        # so it runs the same way: same model, no thinking, its own stage.
        if self.settings.review_summaries:
            self.reviewer = (
                SummaryReviewPrompt.for_language(self.language).get_prompt()
                | self.llm_factory.get_model(
                    model_id=model_id,
                    temperature=0.0,
                    stage="summary-review",
                    enable_thinking=False,
                    max_tokens=max_tokens,
                )
                | HTMLTagOutputParser(tag_names=["summary"], required_tags=["summary"])
            )
        return prompt | summarization_llm | output_parser

    @measure_execution_time
    def process_posts(self, posts: list[Post]) -> list[Post]:
        substantive_posts = self._gate_by_content_length(posts)
        if not substantive_posts:
            logger.warning("No posts had sufficient content to summarize.")
            return []
        if self.settings.use_filtering:
            posts_to_process = self._filter_posts(substantive_posts)
            if not posts_to_process:
                logger.warning("No posts remained after filtering.")
                return []
        else:
            posts_to_process = substantive_posts
        # Rank and apply max_posts BEFORE summarizing, so we only pay to
        # summarize the posts that will actually ship (summarization is the
        # expensive LLM step).
        return self._summarize_lineup(posts_to_process)

    # How many times a failed summary may be replaced by the next-ranked post.
    # Bounded so a systematic failure (a rejected request shape) costs a few
    # extra calls, not one per eligible post.
    MAX_BACKFILL_ROUNDS: ClassVar[int] = 2
    ranker: EditorialRanker | None = None
    reviewer: Runnable | None = None

    def _summarize_lineup(self, eligible: list[Post]) -> list[Post]:
        """Summarize the issue's line-up, replacing posts whose summary failed.

        Selection happens BEFORE summarizing so only shipped posts are paid for.
        But a post whose summary then failed simply vanished: the issue went out
        a card short even when other posts had passed the filter, and the post
        lost was usually the top-ranked one. Each round re-selects from the
        eligible posts minus the failures — so the source and product caps still
        hold —
        and summarizes only the posts not yet done.
        """
        pool = list(eligible)
        done: dict[str, Post] = {}
        lineup = self._rank_ties(pool, self._select_for_digest(pool))
        for round_number in range(self.MAX_BACKFILL_ROUNDS + 1):
            pending = [p for p in lineup if p.link not in done]
            if not pending:
                break
            for post in self._summarize_posts(pending):
                done[post.link] = post
            failed = {p.link for p in pending if p.link not in done}
            if not failed:
                break
            pool = [p for p in pool if p.link not in failed]
            if round_number == self.MAX_BACKFILL_ROUNDS:
                logger.warning(
                    "%d summary failure(s) left after %d backfill round(s); "
                    "the issue ships short.",
                    len(failed),
                    self.MAX_BACKFILL_ROUNDS,
                )
                break
            lineup = self._select_for_digest(pool)
            logger.warning(
                "%d summary failure(s); refilling the line-up from the next-ranked "
                "eligible posts.",
                len(failed),
            )
        return [p for p in lineup if p.link in done]

    def _rank_ties(self, posts: list[Post], lineup: list[Post]) -> list[Post]:
        """The line-up again after the editorial ranking ordered the posts tied
        at its cut, or unchanged when nothing is tied or ranking is off."""
        tied, slots = editorial_candidates(posts, lineup)
        if not (self.ranker and tied):
            return lineup
        if not self.ranker.rank(tied, self.settings.included_topics, slots):
            return lineup
        return self._select_for_digest(posts)

    def _select_for_digest(self, posts: list[Post]) -> list[Post]:
        return select_for_digest(
            posts,
            self.settings.max_posts,
            self.settings.max_per_source,
            self.settings.max_per_product,
        )

    def _gate_by_content_length(self, posts: list[Post]) -> list[Post]:
        """Drop posts whose visible text is too thin to summarize well.

        Dropped posts are recorded in ``filtered_out_posts`` so the run report
        shows them.
        """
        substantive, dropped = gate_by_content_length(
            posts, self.settings.min_content_length
        )
        self.filtered_out_posts.extend(dropped)
        return substantive

    def _filter_posts(self, posts: list[Post]) -> list[Post]:
        valid_posts = [p for p in posts if p.content]
        # Reachable only with min_content_length=0 (the gate above otherwise
        # requires real text). Record rather than drop, so a post can never
        # vanish from BOTH the surviving list and the filtered-out report.
        for post in posts:
            if not post.content:
                self.filtered_out_posts.append(
                    (post, "No content available to evaluate.")
                )
                logger.warning("Post '%s' has no content; skipping.", post.title)
        if not valid_posts:
            return []

        included = ", ".join(self.settings.included_topics)
        excluded = ", ".join(self.settings.excluded_topics)
        strip_markup = self.settings.filter_on_visible_text

        def prepare_inputs(items: list[Post]) -> list[dict[str, Any]]:
            return [
                {
                    # The filter scores topic relevance and quality, both of which
                    # live in the prose — markup carries none of it. Measured on a
                    # real run, raw HTML was 8x the visible text (one page: 77,417
                    # chars of HTML around 5,669 chars of article), so sending HTML
                    # meant ~87% of filtering input tokens were nav bars, inline
                    # styles and scripts. Summarization still receives the full
                    # HTML, which it needs for code blocks, tables and image URLs.
                    "post": visible_text(post.content)
                    if strip_markup
                    else post.content,
                    "original_title": post.title,
                    # Provenance is evidence the text may not state: an Amazon
                    # Science post rarely names Amazon, and scored as off-topic.
                    "source_url": str(post.link),
                    "included_topics": included,
                    "excluded_topics": excluded,
                }
                for post in items
            ]

        responses = self.batch_processor.execute_with_fallback(
            items_to_process=valid_posts,
            prepare_inputs_func=prepare_inputs,
            batch_func=self.filter.batch,
            sequential_func=self.filter.invoke,
            task_name="filtering",
        )
        filtered_posts = []
        # Lengths are guaranteed equal (both batch and sequential-fallback paths
        # preserve positional alignment), so strict=True catches any regression.
        for post, response in zip(valid_posts, responses, strict=True):
            if response is None:
                # The model call failed for this post even after fallback.
                self.filtered_out_posts.append(
                    (post, f"{FILTER_FAILED} (no model response).")
                )
                logger.warning("No filter response for '%s'; skipping.", post.title)
                continue
            if not str(response.get("score") or "").strip():
                # No score at all is a failed call, not a verdict. Defaulting it
                # to 0.0 filed a refusal, a truncated answer or a malformed one
                # under "low relevance", indistinguishable from a real low score
                # — so a model that declined every post read as a quiet week.
                logger.error(
                    "Filter response for '%s' has no score; treating it as a "
                    "failed call. Response: %s",
                    post.title,
                    response,
                )
                self.filtered_out_posts.append(
                    (post, f"{FILTER_FAILED} (no score in model response).")
                )
                continue
            try:
                score = float(response["score"])
                # Out of [0,1] is a failed call, not a verdict: clamping the
                # model's "8.5" (meant as 0.85) to 1.0 would rank it first.
                # A value off the rubric's anchors is only logged.
                if not 0.0 <= score <= 1.0:
                    logger.error(
                        "Filter score %.3f for '%s' is outside [0,1]; treating it "
                        "as a failed call.",
                        score,
                        post.title,
                    )
                    self.filtered_out_posts.append(
                        (post, f"{FILTER_FAILED} (score {score} out of range).")
                    )
                    continue
                if not is_anchor(score):
                    logger.info(
                        "Filter score %.3f for '%s' is not one of the rubric's anchors.",
                        score,
                        post.title,
                    )
                reason = response.get("reason", "No reason provided.")
                post.score = score
                post.filter_reason = str(reason).strip()
                product = str(response.get("product") or "").strip()
                post.product = product if product_key(product) else ""
                post.impact = _impact(response.get("impact"), post.title)
                if score >= self.settings.min_score:
                    filtered_posts.append(post)
                    # The reason too: a pick is audited as often as a rejection.
                    logger.info(
                        "Post '%s' passed filter with score %.2f (impact %d, "
                        "product: %s). Reason: %s",
                        post.title,
                        score,
                        post.impact,
                        post.product or "-",
                        reason,
                    )
                else:
                    self.filtered_out_posts.append((post, reason))
                    logger.info(
                        "Post '%s' filtered out with score %.2f. Reason: %s",
                        post.title,
                        score,
                        reason,
                    )
            except (ValueError, TypeError) as e:
                logger.error(
                    "Could not parse filter response for '%s': %s. Response: %s",
                    post.title,
                    e,
                    response,
                )
                # Record it so the post is accounted for in the run report
                # rather than silently vanishing from both lists.
                self.filtered_out_posts.append((post, f"{FILTER_UNPARSEABLE}: {e}"))
        return filtered_posts

    def _summarize_posts(self, posts: list[Post]) -> list[Post]:
        """Summarize ``posts`` in place and return ONLY the ones that succeeded.

        The success set is returned explicitly rather than inferred afterwards
        from ``post.summary`` being non-empty. That inference was subtly wrong:
        any pre-existing text in the field (the RSS teaser, before it stopped
        being seeded — see ``post_from_entry``) made a FAILED summarization look
        successful, so the post shipped its teaser as the article body while also
        appearing in the filtered-out report.
        """
        if not posts:
            return []

        def prepare_inputs(items: list[Post]) -> list[dict[str, Any]]:
            # Site furniture is stripped but the markup is kept: the summary
            # needs the code blocks, tables and image URLs that live in it.
            return [
                {
                    "post": content_html(post.content)
                    if self.settings.summarize_on_cleaned_html
                    else post.content
                }
                for post in items
            ]

        summaries = self.batch_processor.execute_with_fallback(
            items_to_process=posts,
            prepare_inputs_func=prepare_inputs,
            batch_func=self.summarizer.batch,
            sequential_func=self.summarizer.invoke,
            task_name="summarization",
        )
        succeeded: list[Post] = []
        for post, summary_data in zip(posts, summaries, strict=True):
            if summary_data is None:
                logger.warning(
                    "No summary produced for '%s' (model call failed).", post.title
                )
                # Record so the post is accounted for in the run report and, if
                # every summary fails, the empty-digest alert fires instead of a
                # silent empty send. Mirrors _filter_posts' failure handling.
                self.filtered_out_posts.append(
                    (post, f"{SUMMARY_FAILED} (no model response).")
                )
                continue
            try:
                summary_output = SummaryOutput.model_validate(summary_data)
                finalized = self._finalize_summary(post, summary_output.summary)
                if problem := self._unusable_summary(finalized):
                    logger.warning("Summary for '%s' rejected: %s", post.title, problem)
                    self.filtered_out_posts.append(
                        (post, f"{SUMMARY_FAILED} ({problem}).")
                    )
                    continue
                summary_output, finalized = self._review(
                    post, summary_output, finalized
                )
                post.summary = self._fit_length(post, summary_output, finalized)
                post.one_liner = summary_output.one_liner
                post.tags = summary_output.tags
                post.urls = summary_output.urls
                if unsourced := unsourced_urls(post.urls, post.content):
                    logger.warning(
                        "%d reference link(s) for '%s' are not present in the "
                        "source article (kept, but verify): %s",
                        len(unsourced),
                        post.title,
                        unsourced,
                    )
                succeeded.append(post)
            except Exception as e:
                logger.error(
                    "Failed to parse summary for post '%s': %s. Data: %s",
                    post.title,
                    e,
                    summary_data,
                )
                self.filtered_out_posts.append((post, f"{SUMMARY_INVALID}: {e}"))
        return succeeded

    # How much of the draft's visible text a review may remove before it reads
    # as a rewrite rather than a correction, and how much it may add.
    REVIEW_LENGTH_RANGE: ClassVar[tuple[float, float]] = (0.6, 1.05)

    def _review(
        self, post: Post, output: SummaryOutput, finalized: str
    ) -> tuple[SummaryOutput, str]:
        """The summary after one checklist review, or as it was.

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
                    "post": content_html(post.content)
                    if self.settings.summarize_on_cleaned_html
                    else post.content,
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
        if problem := self._unusable_summary(checked) or review_overreach(
            finalized, checked, self._length, self.REVIEW_LENGTH_RANGE
        ):
            logger.warning(
                "Review of '%s' discarded (%s); keeping the draft.", post.title, problem
            )
            return output, finalized
        logger.info(
            "Summary of '%s' reviewed: %d -> %d.",
            post.title,
            self._length(finalized),
            self._length(checked),
        )
        return reviewed, checked

    # The budget's upper end (KO characters, EN words), and how far past it a
    # summary may run before it is sent back once to be shortened.
    LENGTH_LIMIT: ClassVar[dict[Language, int]] = {
        Language.KO: KO_LENGTH_BAND[1],
        Language.EN: EN_LENGTH_BAND[1],
    }
    LENGTH_TOLERANCE: ClassVar[float] = 1.1

    def _length(self, summary_html: str) -> int:
        text = visible_text(summary_html)
        return len(text) if self.language is Language.KO else len(text.split())

    # The length a shortening aims for: the middle of the band, so a rewrite
    # that undershoots its target still lands under the limit.
    LENGTH_TARGET: ClassVar[dict[Language, int]] = {
        Language.KO: sum(KO_LENGTH_BAND) // 2,
        Language.EN: sum(EN_LENGTH_BAND) // 2,
    }
    # Two rounds at most: without thinking, one rewrite cut a quarter of the
    # excess at best (2026-12-12: 7,565 -> 7,329), and each round is one call.
    MAX_SHORTENING_ROUNDS: ClassVar[int] = 2

    # No transport retries: shortening is cosmetic, and retrying it could push
    # the run past the Batch attempt timeout, which loses the whole issue.
    def _shorten(self, summary_html: str, measured: int) -> dict[str, Any]:
        target = self.LENGTH_TARGET[self.language]
        return self.shortener.invoke(
            {
                "summary": summary_html,
                "measured": measured,
                "limit": self.LENGTH_LIMIT[self.language],
                "target": target,
                "cut": measured - target,
            }
        )

    def _fit_length(self, post: Post, output: SummaryOutput, finalized: str) -> str:
        """``finalized``, or a shortened rewrite if it runs well past the budget.

        A rewrite is kept only if it is usable and shorter, and a second round
        runs only while it is still over; any failure keeps the best version so
        far, since a long summary is a flaw and a lost one is not.
        """
        limit = self.LENGTH_LIMIT[self.language]
        best, best_html = self._length(finalized), finalized
        draft = output.summary
        for _ in range(self.MAX_SHORTENING_ROUNDS):
            if best <= limit * self.LENGTH_TOLERANCE:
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
            revised_length = self._length(shortened)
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
            if self._unusable_summary(shortened) or revised_length >= best:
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
        if best > limit * self.LENGTH_TOLERANCE:
            logger.warning(
                "Summary of '%s' ships at %d, over the %d limit.",
                post.title,
                best,
                limit,
            )
        return best_html

    # Summary tags read as plain text. Not one_liner: _clean_one_liner already
    # decodes it once, and a second decode turned "List&lt;String&gt;" into
    # "List" on the card.
    SUMMARY_TEXT_TAGS: ClassVar[list[str]] = ["tags"]
    # A real summary is thousands of characters (KO band 4,000-6,000, EN
    # 1,300-2,000 words). A refusal, a "too short to summarize" reply or a
    # repair that wrapped either of them in tags is a sentence or two. The floor
    # sits far below the band so a terse but genuine summary still ships.
    MIN_SUMMARY_SHARE: ClassVar[float] = 0.3
    EN_MIN_WORDS: ClassVar[int] = 400

    def _unusable_summary(self, summary_html: str) -> str | None:
        """Why this summary must not ship, or None if it may.

        The output parser only checks that a ``<summary>`` tag exists. Without
        this, a refused or empty answer that the repair model wrapped in tags
        was published as an article card.
        """
        text = visible_text(summary_html)
        if self.language is Language.KO:
            minimum = int(KO_LENGTH_BAND[0] * self.MIN_SUMMARY_SHARE)
            if len(text) < minimum:
                return f"{len(text)} visible chars, below {minimum}"
            if not is_korean(text):
                return "not written in Korean"
        elif len(text.split()) < self.EN_MIN_WORDS:
            return f"{len(text.split())} words, below {self.EN_MIN_WORDS}"
        return None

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
