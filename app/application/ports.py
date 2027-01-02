"""What the application needs from the outside world, as interfaces.

The services here depend on these protocols; the adapters in ``app.adapters``
implement them, and ``app.main`` wires one to the other.
"""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from langchain_core.runnables import Runnable

from app.domain.constants import LanguageModelId
from app.domain.crawl import CrawlReport
from app.domain.newsletter import BuildConfiguration
from app.domain.post import Post


class PostSource(Protocol):
    """Every configured source, crawled once per run."""

    #: Per-source health of the last ``collect_posts`` call.
    report: CrawlReport

    def collect_posts(self, start_date: datetime, end_date: datetime) -> list[Post]:
        """The posts published in ``[start_date, end_date)``, deduplicated."""


class ObjectStore(Protocol):
    """The run's bucket: recipient lists, the delivery ledger and the archive.

    Every method reports failure as a falsy return and logs why, so a caller
    decides what a missing object means.
    """

    def download(self, key: str, local_path: Path) -> bool:
        """Copy the object at ``key`` to ``local_path``."""

    def read_json(self, key: str) -> dict[str, Any] | None:
        """The JSON object at ``key``, or None if it is absent or unreadable."""

    def write_json(self, key: str, payload: dict[str, Any]) -> bool:
        """Write ``payload`` to ``key``.

        Raises:
            ObjectChanged: Someone else wrote ``key`` since this store read it.
        """

    def upload(self, local_path: Path, prefix: str = "", *, new: bool = False) -> bool:
        """Store ``local_path`` under ``prefix``, keeping its file name.

        Raises:
            ObjectChanged: ``new`` was asked for and the object already exists.
        """


class Mailer(Protocol):
    """Sends the issue."""

    def send(
        self, subject: str, sender: str, recipients: list[str], html_content: str
    ) -> bool:
        """Send one HTML message; False if it was not accepted."""

    def suppressed_destinations(self) -> set[str]:
        """Lowercased addresses the mail service will silently drop."""


class AlarmPublisher(Protocol):
    """Where an operator alarm goes."""

    def publish(self, subject: str, message: str) -> None:
        """Publish one alarm; may raise, so callers decide whether that matters."""


class NewsletterBuilderPort(Protocol):
    """Renders the issue."""

    def build(
        self, posts: list[Post], config: BuildConfiguration
    ) -> tuple[Path, list[str]]:
        """The newsletter file, its cards in the order of ``posts``, and the file names of the standalone articles."""


class ChatModelProvider(Protocol):
    """Builds the chat model each pipeline stage calls."""

    def get_model(
        self,
        model_id: LanguageModelId,
        *,
        temperature: float = ...,
        max_tokens: int | None = None,
        enable_thinking: bool = False,
        effort: str | None = None,
        stage: str | None = None,
    ) -> Runnable:
        """A model configured for one stage; ``stage`` labels its token usage."""


#: The pixel width of a mail-displayable image at a URL (0 if unknown), or None
#: if mail clients would not display it.
ImageProbe = Callable[[str], int | None]
