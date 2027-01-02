"""Stand-ins for the models behind the services, shared by their tests."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

from langchain_core.runnables import RunnableLambda

from app.application.select import PostSelector
from app.application.write import SummaryWriter
from app.domain.constants import LanguageModelId
from app.domain.post import Post
from app.domain.summary import SummarizationOptions

# A summary long enough to clear the usable-summary floor, so tests about tags, images
# and alignment are not tripped by it (that floor has its own tests).
BODY = "<p>" + "모델이 실제로 받은 본문을 바탕으로 요약한 문장입니다. " * 60 + "</p>"


def make_post(title: str, content: str = "body", source: str = "unknown") -> Post:
    return Post(
        title=title,
        link=f"https://example.com/{title}",
        published_date=datetime.now(UTC),
        content=content,
        source=source,
    )


class Models:
    """A ``ChatModelProvider`` whose models fail the test that calls them by accident.
    ``requested`` is what each stage asked for."""

    def __init__(self) -> None:
        self.requested: dict[str, dict[str, Any]] = {}

    def get_model(self, **kwargs: Any) -> RunnableLambda:
        stage = kwargs["stage"]
        self.requested[stage] = kwargs

        def unexpected(_prompt: Any) -> None:
            raise AssertionError(f"the '{stage}' model was not expected to be called")

        return RunnableLambda(unexpected)


class Chain:
    """Answers a batch with the queued responses, in order; None is a failed call.
    ``inputs`` is what it was sent."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.inputs: list[dict[str, Any]] = []

    def batch(self, inputs: list[dict[str, Any]], **_: Any) -> list[Any]:
        self.inputs.extend(inputs)
        return [RuntimeError("down") if r is None else r for r in self.responses]


def options(**overrides: Any) -> SummarizationOptions:
    return SummarizationOptions.model_validate(
        {
            "filtering_model_id": LanguageModelId.GPT_6_1_SOL,
            "summarization_model_id": LanguageModelId.CLAUDE_V5_5_SONNET,
        }
        | overrides
    )


def selector(
    answers: list[Any] | None = None, *, min_content_length: int = 0, **overrides: Any
) -> PostSelector:
    """The real selector, its filter answering with ``answers``."""
    made = PostSelector(
        Models(),
        options(**overrides),
        min_content_length=min_content_length,
        give_up_at=time.monotonic(),
    )
    if answers is not None:
        made.filter = Chain(answers)  # type: ignore[assignment]
    return made


def writer(answers: list[Any] | None = None, **overrides: Any) -> SummaryWriter:
    """The real writer, its first draft being ``answers``. Every image loads."""
    made = SummaryWriter(
        Models(), options(**overrides), lambda _url: 0, give_up_at=time.monotonic()
    )
    if answers is not None:
        made.drafter = Chain(answers)  # type: ignore[assignment]
    return made
