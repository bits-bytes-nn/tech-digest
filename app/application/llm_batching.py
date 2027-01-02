"""LLM call plumbing shared by the services: concurrent calls with one retry budget,
the retry policy, and the tag parser for model output."""

import functools
import itertools
import logging
import random
import time
from collections.abc import Callable
from typing import Any

import tenacity
from botocore.exceptions import ClientError, HTTPClientError
from botocore.exceptions import ConnectionError as BotoConnectionError
from bs4 import BeautifulSoup
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import Field

logger = logging.getLogger(__name__)


# Waits between attempts, shared by ``call_all`` and ``retry_with_backoff``; the
# attempt count applies to the latter's single calls only.
MAX_RETRIES: int = 5
RETRY_MAX_WAIT: int = 120
RETRY_MULTIPLIER: float = 30.0

# Bedrock error codes that can succeed on a later attempt: throttling and
# server-side faults. Every other code a ClientError carries — ValidationException,
# AccessDeniedException, ResourceNotFoundException — fails identically every time.
RETRYABLE_ERROR_CODES: frozenset[str] = frozenset(
    {
        "InternalServerException",
        "ModelErrorException",
        "ModelNotReadyException",
        "ModelTimeoutException",
        "ServiceUnavailableException",
        "ThrottlingException",
        "TooManyRequestsException",
    }
)


class EmptyModelOutput(ValueError):
    """The model returned nothing where a required tag was expected.

    Deliberately NOT an ``OutputParserException``: ``OutputFixingParser`` would
    hand the empty completion to the repair model, which then writes a summary
    from nothing — and that invention shipped as an article card.
    """


def is_retryable(error: BaseException) -> bool:
    """Whether another attempt at the call that raised ``error`` could succeed.

    Throttling, server faults, dropped connections and timeouts can. Anything
    else is permanent: a 400 for a bad request shape or a missing permission, a
    bug in this code, or malformed output the repair model already had one try
    at.

    Only the explicit cause chain (``raise ... from``) is walked. The implicit
    ``__context__`` also links an exception raised while HANDLING another, which
    made a bug inside the repair path look like the parse error it was handling.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ClientError):
            code = current.response.get("Error", {}).get("Code", "")
            return code in RETRYABLE_ERROR_CODES
        if isinstance(current, BotoConnectionError | HTTPClientError | TimeoutError):
            return True
        current = current.__cause__
    return False


def _retry_log_callback(operation_name: str) -> Callable:
    def log_retry(retry_state):
        logger.warning(
            "Retrying '%s' (attempt %d failed). Waiting %.1fs",
            operation_name,
            retry_state.attempt_number,
            retry_state.next_action.sleep if retry_state.next_action else 0,
        )

    return log_retry


def retry_with_backoff(
    operation_name: str,
    multiplier: float = RETRY_MULTIPLIER,
    max_wait: int = RETRY_MAX_WAIT,
    attempts: int = MAX_RETRIES,
) -> Callable:
    """Exponential-backoff retry for errors ``is_retryable`` accepts, logging
    each attempt. Up to one ``multiplier`` of random delay is added, so calls
    throttled together do not retry in step."""
    return tenacity.retry(
        retry=tenacity.retry_if_exception(is_retryable),
        wait=tenacity.wait_exponential(multiplier=multiplier, max=max_wait)
        + tenacity.wait_random(0, multiplier if max_wait else 0),
        stop=tenacity.stop_after_attempt(attempts),
        before_sleep=_retry_log_callback(operation_name),
        reraise=True,
    )


# How long a run keeps retrying its filter and summary calls, all of them together.
# An outage shorter than this delays the issue instead of costing it its best posts.
# The rest of the 90-minute Batch attempt covers a last round in which every call of a
# 50-post week hangs: ten waves of five calls, five minutes each.
RETRY_BUDGET_SECONDS: int = 35 * 60


def call_all(
    chain: Runnable,
    inputs: list[dict[str, Any]],
    *,
    task: str,
    max_concurrency: int,
    give_up_at: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> list[Any]:
    """``chain``'s answer for each input, in order, or the exception that it ended in.

    Inputs that failed for a reason that can pass (see ``is_retryable``) are called
    again in rounds until ``give_up_at``; the others keep their result and are not
    billed twice.
    """
    results: list[Any] = [None] * len(inputs)
    pending = list(range(len(inputs)))
    for attempt in itertools.count():
        answers = chain.batch(
            [inputs[i] for i in pending],
            config=RunnableConfig(max_concurrency=max_concurrency),
            return_exceptions=True,
        )
        for index, answer in zip(pending, answers, strict=True):
            results[index] = answer
        failed = [i for i in pending if isinstance(results[i], Exception)]
        pending = [i for i in failed if is_retryable(results[i])]
        wait = min(RETRY_MULTIPLIER * 2**attempt, RETRY_MAX_WAIT)
        wait += random.uniform(0, RETRY_MULTIPLIER)
        if not pending or clock() + wait > give_up_at:
            break
        logger.warning(
            "%d of %d '%s' calls failed (%s); trying again in %.0fs",
            len(pending),
            len(inputs),
            task,
            error_name(results[pending[0]]),
            wait,
        )
        sleep(wait)
    for index in failed:
        logger.error("A '%s' call failed for good: %s", task, results[index])
    return results


def error_name(error: BaseException) -> str:
    """What failed, short enough for an alert: the service's code or the exception."""
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, ClientError):
            return str(current.response.get("Error", {}).get("Code", "ClientError"))
        current = current.__cause__
    return type(error).__name__


class HTMLTagOutputParser(BaseOutputParser):
    tag_names: str | list[str]
    # Tags that MUST be present and non-empty; if any is missing the parser
    # raises OutputParserException so a wrapping OutputFixingParser actually
    # triggers its repair model. Empty by default to preserve lenient behavior
    # (the filter tolerates missing optional fields downstream).
    required_tags: list[str] = Field(default_factory=list)
    # Tags whose value is plain text (a title, a score, a tag list), returned as
    # text rather than serialized inner HTML. decode_contents() re-escapes "&",
    # so "Q&A" came back as "Q&amp;A" and the template's autoescape then showed
    # the reader "Q&amp;A".
    text_tags: list[str] = Field(default_factory=list)

    def parse(self, text: str) -> str | dict[str, str]:
        if not text or not text.strip():
            if self.required_tags:
                raise EmptyModelOutput(
                    f"Empty model output; required tags missing: {self.required_tags}"
                )
            return {} if isinstance(self.tag_names, list) else ""
        soup = BeautifulSoup(text, "html.parser")
        parsed: dict[str, str] = {}
        tag_list = (
            self.tag_names if isinstance(self.tag_names, list) else [self.tag_names]
        )
        for tag_name in tag_list:
            if tag := soup.find(tag_name):
                if tag_name in self.text_tags and hasattr(tag, "get_text"):
                    parsed[tag_name] = tag.get_text().strip()
                elif hasattr(tag, "decode_contents"):
                    parsed[tag_name] = str(tag.decode_contents()).strip()
                else:
                    parsed[tag_name] = str(tag).strip()
        missing = [t for t in self.required_tags if not parsed.get(t)]
        if missing:
            raise OutputParserException(
                f"Required tag(s) missing or empty in model output: {missing}. "
                f"Got tags: {sorted(parsed)}"
            )
        if isinstance(self.tag_names, list):
            return parsed
        return next(iter(parsed.values()), "")

    def get_format_instructions(self) -> str:
        """The tag contract, for ``OutputFixingParser``'s repair prompt.

        Without this method the repair never ran: the fixing parser falls back to
        a prompt with no ``instructions`` slot filled, and langchain_classic's
        template requires one, so every repair attempt raised ``KeyError`` before
        the fixing model was called — and the whole summarization was retried
        instead.
        """
        tags = self.tag_names if isinstance(self.tag_names, list) else [self.tag_names]
        lines = [
            "Return the content wrapped in these XML-style tags, each opened and "
            "closed exactly once: " + ", ".join(f"<{t}>...</{t}>" for t in tags) + "."
        ]
        if self.required_tags:
            lines.append(
                "These tags must be present and non-empty: "
                + ", ".join(f"<{t}>" for t in self.required_tags)
                + "."
            )
        lines.append(
            "Keep the original wording and markup inside the tags; only fix the "
            "structure."
        )
        return " ".join(lines)

    @property
    def _type(self) -> str:
        return "html_tag_output_parser"


def measure_execution_time(func: Callable) -> Callable:
    """Log how long a (synchronous) call took."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        execution_time = time.time() - start_time
        logger.info(
            "'%s' execution time: %.2fs (%.2fmin)",
            func.__name__,
            execution_time,
            execution_time / 60,
        )
        return result

    return wrapper
