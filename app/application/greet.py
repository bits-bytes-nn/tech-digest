import logging

from langchain_core.output_parsers import StrOutputParser

from app.application.llm_batching import EmptyModelOutput, retry_with_backoff
from app.application.ports import ChatModelProvider
from app.application.prompts.prompts import GreetingPrompt, GreetingRevisionPrompt
from app.domain.constants import Language, LanguageModelId
from app.domain.text import measure_greeting

logger = logging.getLogger(__name__)

# Output cap for the greeting call. Left unset, the request reserves the model's
# full output maximum against the tokens-per-minute quota; this leaves ample room
# for a paragraph plus the reasoning some models do whether asked or not.
GREETING_MAX_TOKENS: int = 4096


class Greeter:
    def __init__(
        self,
        models: ChatModelProvider,
        greeting_model_id: LanguageModelId,
        language: Language = Language.KO,
    ):
        self.greeting_model_id = greeting_model_id
        self.language = language
        greeting_llm = models.get_model(
            model_id=greeting_model_id,
            temperature=0.4,
            max_tokens=GREETING_MAX_TOKENS,
            stage="greeting",
        )
        self.greeter = (
            GreetingPrompt.for_language(language).get_prompt()
            | greeting_llm
            | StrOutputParser()
        )
        self.reviser = (
            GreetingRevisionPrompt.for_language(language).get_prompt()
            | greeting_llm
            | StrOutputParser()
        )

    @property
    def length_range(self) -> tuple[int, int]:
        return (
            GreetingPrompt.KO_LENGTH_RANGE
            if self.language is Language.KO
            else GreetingPrompt.EN_WORD_RANGE
        )

    def greet(self, context: str | None = None) -> str:
        """Generate the intro, then verify its length and revise once if needed.

        The greeting sits above the first article card, so an over-long intro
        pushes real content below the fold — and length is the constraint the
        cheap greeting model misses most often. Measuring it in code and feeding
        the number back beats restating the rule more loudly in the prompt.
        A still-out-of-range revision is kept, not retried further: a slightly
        long greeting is a cosmetic flaw and must never fail the digest.
        """
        draft = self._generate(context)
        greeting = self._enforce_length(draft)
        if not greeting.strip():
            # A refusal or a thinking-only reply; the caller ships the fixed
            # intro instead of a blank paragraph.
            raise EmptyModelOutput("the greeting model returned no text")
        # The one spacing slip a model keeps making; fixed in code, not prompted.
        return (
            greeting.replace("이번주", "이번 주")
            if self.language is Language.KO
            else greeting
        )

    @retry_with_backoff("greeting")
    def _generate(self, context: str | None = None) -> str:
        return self.greeter.invoke({"context": context or ""})

    @retry_with_backoff("greeting-revision")
    def _revise(self, draft: str, measured: int) -> str:
        low, high = self.length_range
        return self.reviser.invoke(
            {
                "draft": draft,
                "measured": measured,
                "target_min": low,
                "target_max": high,
                "target": (low + high) // 2,
            }
        )

    def _enforce_length(self, draft: str) -> str:
        low, high = self.length_range
        measured = measure_greeting(draft, self.language)
        if low <= measured <= high:
            logger.debug("Greeting length %d within [%d, %d].", measured, low, high)
            return draft
        logger.warning(
            "Greeting length %d outside [%d, %d]; requesting one revision.",
            measured,
            low,
            high,
        )
        try:
            revised = self._revise(draft, measured)
        except Exception as e:
            logger.error("Greeting revision failed (%s); keeping the draft.", e)
            return draft
        revised_measured = measure_greeting(revised, self.language)
        if low <= revised_measured <= high:
            logger.info(
                "Greeting revised from %d to %d units.", measured, revised_measured
            )
            return revised

        # Neither attempt landed in the window — keep whichever is closer to it,
        # so a failed revision can never make the greeting worse than the draft.
        def distance(value: int) -> int:
            return max(low - value, value - high, 0)

        logger.warning(
            "Greeting still outside [%d, %d] after revision (%d units); "
            "keeping the closer of the two.",
            low,
            high,
            revised_measured,
        )
        return revised if distance(revised_measured) < distance(measured) else draft
