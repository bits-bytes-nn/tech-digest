"""Sending the issue: who gets it, and a ledger so a retry never sends twice."""

import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from app.application.ports import Mailer, ObjectStore
from app.configs import Config
from app.domain.alarms import validate_email, validate_emails
from app.domain.constants import ISSUE_LANGUAGE, LocalPaths, S3Paths
from app.domain.newsletter import header_title, issue_filename
from app.domain.text import mask_emails

logger = logging.getLogger(__name__)

# SES caps this account at 1 message per second (MaxSendRate, checked
# 2026-10-10; the account is still in the SES sandbox). 0.5s sent at twice
# that and relied on burst tolerance; a throttled send is a reader dropped.
SEND_INTERVAL_SECONDS: Final[float] = 1.1
# Where an explicit --recipients run archives its build, under the newsletters/
# and articles/ prefixes, so a test send never replaces a delivered issue.
TEST_RUN_PREFIX: Final[str] = "tests"


def stored_issue(
    config: Config, store: ObjectStore, date_suffix: str, root_dir: Path
) -> Path | None:
    """The issue of this date if a run already built it, copied to disk.

    An issue is written once. A run that finds it sends what is left of it, so
    readers served before and after a crash, a rejected send or a missing
    recipients file get the same mail, and no model is paid for twice.
    """
    name = issue_filename("newsletter", config.resources.stage, date_suffix)
    prefix = (config.resources.s3_prefix or "").strip("/")
    key = f"{prefix}/{S3Paths.NEWSLETTERS.value}/{name}".lstrip("/")
    path = root_dir / LocalPaths.OUTPUTS_DIR.value / name
    return path if store.download(key, path) else None


@dataclass
class DeliveryOutcome:
    """What one run's send phase actually did.

    ``skipped`` distinguishes a retry that had nothing left to do from a run that
    found nobody to send to; both attempt zero sends, and only the second is
    alarm-worthy.
    """

    #: Recipients the run resolved, before the already-delivered ledger.
    resolved: int = 0
    #: Recipients skipped because the ledger says this issue already reached them.
    skipped: int = 0
    #: Recipients skipped because SES suppresses them (hard bounce or complaint).
    suppressed: int = 0
    #: Recipients this run actually tried to send to.
    attempted: int = 0
    succeeded: int = 0
    failed: list[str] = field(default_factory=list)
    #: Lines of the recipients file that hold no valid address.
    invalid: int = 0
    #: The ledger could not be written, so a rerun would send again.
    unrecorded: bool = False


def process_newsletter_emails(
    newsletter_path: Path,
    date_suffix: str,
    config: Config,
    store: ObjectStore,
    mailer: Mailer,
    root_dir: Path,
    recipients: list[str] | None = None,
) -> DeliveryOutcome:
    override = recipients is not None
    entries = _recipient_entries(config, store, root_dir, recipients)
    recipients = _unique(validate_emails(entries))
    invalid = sum(not validate_email(entry) for entry in entries)
    if not recipients:
        logger.warning("No recipients found, skipping email sending.")
        return DeliveryOutcome(invalid=invalid)
    newsletter_content = _get_newsletter_content(newsletter_path)
    if not newsletter_content:
        logger.error("Failed to read newsletter content, skipping email sending.")
        return DeliveryOutcome(
            resolved=len(recipients), attempted=len(recipients), failed=recipients
        )
    # An explicit --recipients run is the operator addressing a specific mailbox on
    # purpose (a test send, a resend to one reader), so it neither reads nor writes
    # the ledger. The ledger governs the list-driven issue, which is the only thing
    # a retry can duplicate.
    ledger_key = None if override else _delivery_ledger_key(config, date_suffix)
    outcome = _send_emails_to_recipients(
        recipients,
        newsletter_content,
        date_suffix,
        config,
        store,
        mailer,
        ledger_key=ledger_key,
    )
    outcome.invalid = invalid
    return outcome


def _delivery_ledger_key(config: Config, date_suffix: str) -> str:
    """S3 key of the delivery ledger for one issue.

    Keyed by stage and date, which identify an issue as in the rendered filename.
    Two runs that differ in either are different issues and must not share one.
    """
    prefix = (config.resources.s3_prefix or "").strip("/")
    name = f"delivered-{config.resources.stage}-{date_suffix}-{ISSUE_LANGUAGE}.json"
    return f"{prefix}/{S3Paths.DELIVERIES.value}/{name}".lstrip("/")


def _already_delivered(
    store: ObjectStore, config: Config, ledger_key: str
) -> list[str]:
    """Addresses this issue has already reached, as the ledger spells them.

    Fails OPEN: an unreadable or absent ledger yields an empty list, so the run
    sends to everyone. That is the pre-existing behaviour, and it is the right way
    to be wrong — a duplicate issue is an annoyance, an issue nobody receives is
    the failure this pipeline exists to avoid.
    """
    ledger = store.read_json(ledger_key)
    if not ledger:
        return []
    delivered = ledger.get("delivered")
    if not isinstance(delivered, list):
        logger.warning(
            "Delivery ledger 's3://%s/%s' has no usable 'delivered' list; "
            "treating this issue as undelivered.",
            config.resources.s3_bucket_name,
            ledger_key,
        )
        return []
    return [item for item in delivered if isinstance(item, str)]


def _record_delivery(
    store: ObjectStore,
    config: Config,
    ledger_key: str,
    delivered: list[str],
) -> bool:
    """Persist the delivered set. Called around EVERY send.

    Once per recipient rather than once per run, because the crash this guards
    against can land in the middle of the loop: a ledger written only at the end
    would be absent exactly when it is needed, and the retry would re-send to
    everyone — which is the bug.

    Raises:
        ObjectChanged: Another run is sending this issue. Stopping is what keeps
            readers from getting it twice.
    """
    written = store.write_json(
        ledger_key,
        {
            "stage": config.resources.stage,
            "updated_at": datetime.now(UTC).isoformat(),
            # A snapshot: the caller keeps appending to its list as the loop runs,
            # and a payload that aliases it would not describe this moment.
            "delivered": list(delivered),
        },
    )
    if not written:
        logger.warning(
            "Could not update the delivery ledger 's3://%s/%s'. A retry of this "
            "run may re-send to recipients already served.",
            config.resources.s3_bucket_name,
            ledger_key,
        )
    return written


def _recipient_entries(
    config: Config,
    store: ObjectStore,
    root_dir: Path,
    recipients: list[str] | None = None,
) -> list[str]:
    # `is not None`: an explicit but empty override must reach nobody, never the
    # list (the override has already turned the delivery ledger off).
    if recipients is not None:
        return recipients
    filename = recipients_filename(config)
    recipients_path = root_dir / LocalPaths.ASSETS_DIR.value / filename
    if _download_recipients_file(store, config, filename, recipients_path):
        # utf-8-sig: a list saved by a Windows editor starts with a BOM, which made
        # its first address invalid.
        lines = recipients_path.read_text(encoding="utf-8-sig").splitlines()
        return [line for line in lines if line.strip()]
    return []


def _unique(recipients: list[str]) -> list[str]:
    """Drop repeated addresses, case-insensitively, keeping the first spelling.

    The ledger is read once before the send loop, so it cannot catch a repeat
    WITHIN one run: a list holding both ``a@x.com`` and ``A@x.com`` sent that
    reader the issue twice.
    """
    seen: set[str] = set()
    unique: list[str] = []
    for address in recipients:
        key = address.strip().lower()
        if key not in seen:
            seen.add(key)
            unique.append(address)
    return unique


def recipients_filename(config: Config) -> str:
    base_name, ext = LocalPaths.RECIPIENTS_FILE.value.rsplit(".", 1)
    return f"{base_name}-{config.resources.stage}.{ext}"


def _download_recipients_file(
    store: ObjectStore, config: Config, filename: str, recipients_path: Path
) -> bool:
    s3_key = f"{config.resources.s3_prefix or ''}/{S3Paths.RECIPIENTS.value}/{filename}".lstrip(
        "/"
    )
    return store.download(s3_key, recipients_path)


def _get_newsletter_content(newsletter_path: Path) -> str | None:
    try:
        return newsletter_path.read_text(encoding="utf-8")
    except OSError as e:
        logger.error("Failed to read newsletter file: %s", e)
        return None


def _send_emails_to_recipients(
    recipients: list[str],
    content: str,
    date_suffix: str,
    config: Config,
    store: ObjectStore,
    mailer: Mailer,
    ledger_key: str | None = None,
) -> DeliveryOutcome:
    """Send the issue to each recipient, skipping any the ledger already covers.

    The ledger makes the send loop idempotent PER RECIPIENT, which is the unit the
    harm is measured in. A Batch retry re-runs ``main.py`` from the start, so
    without it a job that died after the first send (most likely a Spot reclaim)
    would deliver the issue again; with it, the retry serves exactly the readers
    not yet reached. An issue-level marker could only say "all" or "none".
    """
    subject = f"[{date_suffix}] {header_title(config.newsletter.header_title)}"
    delivered = _already_delivered(store, config, ledger_key) if ledger_key else []
    already = {address.strip().lower() for address in delivered}
    blocked = mailer.suppressed_destinations()
    outcome = DeliveryOutcome(resolved=len(recipients))

    def record() -> None:
        if ledger_key:
            written = _record_delivery(store, config, ledger_key, delivered)
            outcome.unrecorded = not written

    for recipient in recipients:
        if recipient.strip().lower() in already:
            outcome.skipped += 1
            logger.info(
                "Skipping '%s': this issue was already delivered to them.",
                mask_emails(recipient),
            )
            continue
        if recipient.strip().lower() in blocked:
            outcome.suppressed += 1
            logger.warning(
                "Skipping '%s': on the SES suppression list (bounced or "
                "complained); remove it from the recipients file (the full "
                "address: aws sesv2 list-suppressed-destinations).",
                mask_emails(recipient),
            )
            continue
        # Before the mail as well as after it: a run that has lost the ledger to
        # another one stops here, so two runs of one issue do not both mail a reader.
        record()
        outcome.attempted += 1
        if mailer.send(subject, str(config.newsletter.sender), [recipient], content):
            outcome.succeeded += 1
            delivered.append(recipient)
            record()
        else:
            outcome.failed.append(recipient)
        # Only after a real SES call — a skipped recipient has nothing to pace.
        time.sleep(SEND_INTERVAL_SECONDS)

    logger.info(
        "Email sending complete: %d/%d successful; of %d resolved recipients, "
        "%d already delivered and %d suppressed by SES were skipped.",
        outcome.succeeded,
        outcome.attempted,
        outcome.resolved,
        outcome.skipped,
        outcome.suppressed,
    )
    return outcome
