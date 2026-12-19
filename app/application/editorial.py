import json
import logging

from app.application.llm_batching import HTMLTagOutputParser, retry_with_backoff
from app.application.ports import ChatModelProvider
from app.application.prompts.prompts import EditorialRankingPrompt
from app.domain.constants import LanguageModelId
from app.domain.post import Post

logger = logging.getLogger(__name__)

# Output cap for the ranking call: a list of ids, plus the reasoning the
# filtering models do whether asked or not (the filter's own cap).
EDITORIAL_MAX_TOKENS: int = 8192


def parse_ranking(text: str, count: int) -> list[int]:
    """The 0-based candidate indexes in the model's order, or [] if unreadable.

    The answer must be a comma-separated list of bare ids: digits inside any
    other words ("3 (Claude 4 launch)") would otherwise become ids. A repeated
    id counts once, and ids the model left out are absent, so they rank below
    every listed one. An id that was never offered makes the answer unreadable.
    """
    order: list[int] = []
    for item in (text or "").split(","):
        token = item.strip()
        if not token:
            continue
        if not token.isdigit() or int(token) >= count:
            return []
        if int(token) not in order:
            order.append(int(token))
    return order


class EditorialRanker:
    def __init__(self, models: ChatModelProvider, model_id: LanguageModelId):
        llm = models.get_model(
            model_id=model_id,
            temperature=0.0,
            max_tokens=EDITORIAL_MAX_TOKENS,
            stage="editorial-ranking",
        )
        self.chain = (
            EditorialRankingPrompt.get_prompt()
            | llm
            | HTMLTagOutputParser(tag_names=["ranking"], required_tags=["ranking"])
        )

    @retry_with_backoff("editorial-ranking")
    def _invoke(self, inputs: dict[str, str]) -> dict:
        return self.chain.invoke(inputs)

    def rank(self, posts: list[Post], included_topics: list[str], slots: int) -> bool:
        """Set ``editorial_rank`` on ``posts`` (best = highest); False on failure.

        A failure keeps every rank at 0, so the line-up falls back to impact and
        recency: the ranking refines a choice among posts that all qualify, and
        no failure here may lose the issue. A malformed answer is not re-asked,
        for the same reason the title caser does not re-ask.
        """
        candidates = [
            {
                "id": i,
                "title": p.title,
                "product": p.product,
                "impact": p.impact,
                "reason": p.filter_reason,
            }
            for i, p in enumerate(posts)
        ]
        try:
            answer = self._invoke(
                {
                    "candidates": json.dumps(candidates, ensure_ascii=False),
                    "included_topics": "; ".join(included_topics) or "any",
                    "slots": str(slots),
                }
            )
            order = parse_ranking(str(answer.get("ranking", "")), len(posts))
        except Exception as e:
            logger.error("Editorial ranking failed (%s); ties fall to impact.", e)
            return False
        if not order:
            logger.error(
                "Editorial ranking returned no usable id; ties fall to impact."
            )
            return False
        for place, index in enumerate(order):
            posts[index].editorial_rank = len(order) - place
        logger.info(
            "Editorial ranking of %d tied post(s): %s",
            len(posts),
            [posts[i].title for i in order],
        )
        return True
