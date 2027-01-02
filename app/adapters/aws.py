import json
import logging
import mimetypes
import re
import time
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import make_msgid
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError, HTTPClientError
from botocore.exceptions import ConnectionError as BotoConnectionError
from bs4 import BeautifulSoup, NavigableString

from app.domain.constants import (
    BATCH_ATTEMPT_TIMEOUT_MINUTES,
    BATCH_ATTEMPTS,
    BATCH_RUNNABLE_LIMIT_MINUTES,
)
from app.domain.errors import ObjectChanged
from app.domain.text import mask_emails

logger = logging.getLogger(__name__)

DEFAULT_BATCH_POLL_INTERVAL: int = 30
# The longest a submitted job can live: queued in RUNNABLE until the queue cancels
# it, then every attempt running to its timeout. The waiter must outlast that, or
# run_batch.py reports "failed or timed out" for a job that later succeeds. The
# three limits are the ones deploy_infra configures, so they live in constants.
DEFAULT_BATCH_TIMEOUT: int = (
    BATCH_RUNNABLE_LIMIT_MINUTES + BATCH_ATTEMPTS * BATCH_ATTEMPT_TIMEOUT_MINUTES
) * 60 + 300
# Error codes from describe_jobs that a later poll can get past: throttling and
# Batch's own 5xx (ServerException).
_TRANSIENT_BATCH_ERROR_CODES: frozenset[str] = frozenset(
    {"ServerException", "ThrottlingException", "TooManyRequestsException"}
)


def get_ssm_param_value(boto_session: boto3.Session, param_name: str) -> str:
    ssm_client = boto_session.client("ssm")
    try:
        response = ssm_client.get_parameter(Name=param_name, WithDecryption=True)
        return response["Parameter"]["Value"]
    except ClientError as e:
        logger.error("Failed to get SSM parameter '%s': %s", param_name, e)
        raise


def suppressed_destinations(boto_session: boto3.Session) -> set[str]:
    """Addresses on the SES account suppression list, lowercased.

    SES adds an address after a hard bounce or a complaint and silently drops any
    later send to it, so sending again only wastes a send slot. An empty set on
    failure: the list is an optimisation, and not reading it must not stop
    delivery.
    """
    client = boto_session.client("sesv2")
    found: set[str] = set()
    kwargs: dict[str, Any] = {}
    try:
        while True:
            page = client.list_suppressed_destinations(**kwargs)
            found.update(
                d["EmailAddress"].strip().lower()
                for d in page.get("SuppressedDestinationSummaries", [])
            )
            if not (token := page.get("NextToken")):
                return found
            kwargs["NextToken"] = token
    except (ClientError, BotoCoreError) as e:
        logger.warning("Could not read the SES suppression list: %s", e)
        return set()


# Elements that start a new line in the plain-text part.
_TEXT_BLOCK_TAGS: tuple[str, ...] = (
    "blockquote",
    "div",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "hr",
    "li",
    "p",
    "pre",
    "tr",
)
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none", re.IGNORECASE)


def html_to_text(html: str) -> str:
    """The plain-text alternative to an HTML email.

    One line per block element, a blank line between paragraphs at most, and
    each link's URL after its text so a text-only reader can still open the
    article. Hidden elements (the inbox preheader) are left out. Code keeps its
    indentation, table cells are separated by " | " and list items are marked.
    Titles are set off, and captions go with the images they describe.
    """
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["head", "style", "script"]):
        tag.decompose()
    for tag in soup.find_all(style=_HIDDEN_STYLE):
        tag.decompose()
    # Code is whitespace-sensitive: set it aside before spaces are collapsed.
    code_blocks: list[str] = []
    for pre in soup.find_all("pre"):
        code_blocks.append(pre.get_text().strip("\n"))
        pre.replace_with(NavigableString(f"\n\x00{len(code_blocks) - 1}\x00\n"))
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"])
        if href.removeprefix("mailto:") not in ("", anchor.get_text(strip=True)):
            anchor.append(f" ({href})")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    # Only the data tables inside summaries; the template's layout tables are not
    # rows of values.
    for table in soup.find_all("table", class_="table-bordered"):
        for row in table.find_all("tr"):
            for index, cell in enumerate(row.find_all(["td", "th"])):
                if index:
                    cell.insert_before(NavigableString(" | "))
    for listing in soup.find_all(["ol", "ul"]):
        for number, item in enumerate(listing.find_all("li", recursive=False), 1):
            item.insert(0, f"{number}. " if listing.name == "ol" else "• ")
    for caption in soup.find_all("figcaption"):
        caption.decompose()
    for heading in soup.find_all(["h2", "h3"]):
        heading.insert_before(NavigableString("\n\n"))
        if heading.name == "h2":
            heading.insert(0, NavigableString(f"{'-' * 40}\n"))
    for tag in soup.find_all(_TEXT_BLOCK_TAGS):
        tag.insert_before(NavigableString("\n"))
        tag.append("\n")
    lines = [" ".join(line.split()) for line in soup.get_text().splitlines()]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"
    return re.sub(r"\x00(\d+)\x00", lambda m: code_blocks[int(m.group(1))], text)


# SES errors that hold for the whole account or identity, not one recipient.
ACCOUNT_WIDE_SES_ERRORS: frozenset[str] = frozenset(
    {
        "AccountSendingPausedException",
        "ConfigurationSetSendingPausedException",
        "MailFromDomainNotVerifiedException",
        "AccessDenied",
        "AccessDeniedException",
        "UnrecognizedClientException",
        "InvalidClientTokenId",
        "ExpiredToken",
        "ExpiredTokenException",
    }
)


class MailServiceUnavailableError(RuntimeError):
    """SES refused the send for a reason no other recipient would escape."""


def send_email(
    boto_session: boto3.Session,
    subject: str,
    sender: str,
    recipients: list[str],
    html_content: str,
) -> bool:
    if not recipients:
        logger.warning("No recipients provided for email, skipping send.")
        return False
    ses_client = boto_session.client("ses")
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    if "@" in sender:
        msg["Message-ID"] = make_msgid(domain=sender.split("@")[1])
        # A working opt-out path (RFC 2369). Bulk-sender reputation systems at
        # the major providers expect it on newsletter mail, and without one the
        # only way to stop delivery is to mark the message as spam — which is
        # the outcome that actually damages the sending identity. mailto is the
        # honest mechanism here: the sender mailbox is monitored by the operator,
        # so no fictitious one-click endpoint is advertised.
        msg["List-Unsubscribe"] = f"<mailto:{sender}?subject=unsubscribe>"
    else:
        msg["Message-ID"] = make_msgid()
    # Plain text first: in multipart/alternative the last part is the preferred
    # one. Without a text part, spam filters score the message as HTML-only bulk
    # mail and text-only clients show nothing.
    msg.attach(MIMEText(html_to_text(html_content), "plain", "utf-8"))
    msg.attach(MIMEText(html_content, "html", "utf-8"))
    try:
        response = ses_client.send_raw_email(
            Source=sender,
            Destinations=recipients,
            RawMessage={"Data": msg.as_string()},
        )
        logger.info(
            "Email sent to %d recipients. MessageId: '%s'",
            len(recipients),
            response["MessageId"],
        )
        return True
    except ClientError as e:
        error = e.response.get("Error", {})
        # A spent daily quota comes back as Throttling; no later recipient
        # gets through either.
        quota_spent = "daily message quota" in str(error.get("Message", "")).lower()
        if error.get("Code") in ACCOUNT_WIDE_SES_ERRORS or quota_spent:
            # Every recipient would fail the same way: stop the run (exit 1,
            # FAILED alert) instead of trying each address in turn.
            raise MailServiceUnavailableError(mask_emails(str(e))) from e
        logger.error("Failed to send email via SES: %s", mask_emails(str(e)))
        return False
    except BotoCoreError as e:
        logger.error("Failed to send email via SES: %s", mask_emails(str(e)))
        return False


def submit_batch_job(
    boto_session: boto3.Session,
    job_name: str,
    job_queue: str,
    job_definition: str,
    parameters: dict[str, str] | None = None,
) -> str | None:
    batch_client = boto_session.client("batch")
    try:
        response = batch_client.submit_job(
            jobName=job_name,
            jobQueue=job_queue,
            jobDefinition=job_definition,
            parameters=parameters or {},
        )
        job_id = response["jobId"]
        logger.info(
            "Successfully submitted Batch job '%s' (Job ID: '%s')", job_name, job_id
        )
        return job_id
    except ClientError as e:
        logger.error("Failed to submit Batch job '%s': %s", job_name, e)
        return None


def _is_transient_poll_error(error: ClientError | BotoCoreError) -> bool:
    """Whether a failed ``describe_jobs`` call is worth repeating.

    Throttling, a Batch server fault, a dropped connection or a timed-out read
    can pass; anything else (expired credentials, a denied call) will not.
    """
    if isinstance(error, ClientError):
        code = error.response.get("Error", {}).get("Code", "")
        return code in _TRANSIENT_BATCH_ERROR_CODES
    return isinstance(error, BotoConnectionError | HTTPClientError)


def wait_for_batch_job_completion(
    boto_session: boto3.Session,
    job_id: str,
    poll_interval_seconds: int = DEFAULT_BATCH_POLL_INTERVAL,
    timeout_seconds: int = DEFAULT_BATCH_TIMEOUT,
) -> bool:
    batch_client = boto_session.client("batch")
    start_time = time.time()
    logger.info("Waiting for Batch job '%s' to complete...", job_id)
    while time.time() - start_time < timeout_seconds:
        try:
            response = batch_client.describe_jobs(jobs=[job_id])
            # describe_jobs can return {"jobs": []} right after submit (eventual
            # consistency). That job exists and will run, so keep polling:
            # reporting it as failed invites a re-run that sends the issue twice.
            jobs = response.get("jobs") or []
            status = jobs[0].get("status") if jobs else None
            if not status:
                logger.debug("Job '%s' not visible yet; polling again", job_id)
                time.sleep(poll_interval_seconds)
                continue
            job = jobs[0]
            if status == "SUCCEEDED":
                logger.info("Job '%s' completed successfully.", job_id)
                return True
            if status == "FAILED":
                reason = job.get("statusReason", "No reason provided.")
                logger.error("Job '%s' failed. Reason: %s", job_id, reason)
                return False
            time.sleep(poll_interval_seconds)
        except (ClientError, BotoCoreError) as e:
            # A throttled or dropped status call says nothing about the job, which
            # is still running: keep polling, within the same overall timeout.
            if _is_transient_poll_error(e):
                logger.warning(
                    "Transient error checking Batch job '%s' (%s); polling again.",
                    job_id,
                    e,
                )
                time.sleep(poll_interval_seconds)
                continue
            logger.error(
                "Could not check the status of Batch job '%s' (%s); the job may "
                "still be running.",
                job_id,
                e,
            )
            return False
    logger.warning(
        "Timed out waiting for job '%s' to complete after %d seconds.",
        job_id,
        timeout_seconds,
    )
    return False


class S3ObjectStore:
    """``ObjectStore`` on one S3 bucket."""

    def __init__(self, boto_session: boto3.Session, bucket_name: str) -> None:
        self.client = boto_session.client("s3")
        self.bucket_name = bucket_name
        # The version of each JSON object this run last saw ("" if it was absent).
        self._etags: dict[str, str] = {}

    def _uri(self, key: str) -> str:
        return f"s3://{self.bucket_name}/{key}"

    def _get(self, key: str) -> bytes | None:
        """The object's bytes, or None if it is absent or unreadable."""
        try:
            response = self.client.get_object(Bucket=self.bucket_name, Key=key)
            body = response["Body"].read()
        except (ClientError, BotoCoreError) as e:
            if _error_code(e) in ("NoSuchKey", "404"):
                self._etags[key] = ""
                logger.info("No object at '%s'.", self._uri(key))
            else:
                logger.error("Failed to read '%s': %s", self._uri(key), e)
            return None
        self._etags[key] = response.get("ETag", "")
        return body

    def _put(self, key: str, body: bytes, content_type: str, **condition: Any) -> bool:
        try:
            response = self.client.put_object(
                Bucket=self.bucket_name,
                Key=key,
                Body=body,
                ContentType=content_type,
                **condition,
            )
        except (ClientError, BotoCoreError) as e:
            # 412: the condition does not hold. 409: a write to the key is under way.
            if _error_code(e) in ("PreconditionFailed", "ConditionalRequestConflict"):
                raise ObjectChanged(self._uri(key)) from e
            logger.error("Failed to write '%s': %s", self._uri(key), e)
            return False
        self._etags[key] = response.get("ETag", "")
        return True

    def download(self, key: str, local_path: Path) -> bool:
        if (body := self._get(key)) is None:
            return False
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(body)
        logger.info("Downloaded '%s' to '%s'", self._uri(key), local_path)
        return True

    def read_json(self, key: str) -> dict[str, Any] | None:
        if (body := self._get(key)) is None:
            return None
        try:
            payload = json.loads(body.decode("utf-8"))
        except ValueError as e:
            logger.error("Object '%s' is not readable JSON: %s", self._uri(key), e)
            return None
        if not isinstance(payload, dict):
            logger.error("Object '%s' is JSON but not an object.", self._uri(key))
            return None
        return payload

    def write_json(self, key: str, payload: dict[str, Any]) -> bool:
        condition: dict[str, str] = {}
        if (seen := self._etags.get(key)) is not None:
            condition = {"IfMatch": seen} if seen else {"IfNoneMatch": "*"}
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        return self._put(key, body, "application/json", **condition)

    def upload(self, local_path: Path, prefix: str = "", *, new: bool = False) -> bool:
        key = f"{prefix.strip('/')}/{local_path.name}".lstrip("/")
        condition = {"IfNoneMatch": "*"} if new else {}
        kind = mimetypes.guess_type(local_path.name)[0] or "application/octet-stream"
        if not self._put(key, local_path.read_bytes(), kind, **condition):
            return False
        logger.info("Uploaded '%s' to '%s'", local_path.name, self._uri(key))
        return True


def _error_code(error: ClientError | BotoCoreError) -> str:
    return error.response["Error"]["Code"] if isinstance(error, ClientError) else ""


class SesMailer:
    """``Mailer`` on SES."""

    def __init__(self, boto_session: boto3.Session) -> None:
        self.boto_session = boto_session

    def send(
        self, subject: str, sender: str, recipients: list[str], html_content: str
    ) -> bool:
        return send_email(self.boto_session, subject, sender, recipients, html_content)

    def suppressed_destinations(self) -> set[str]:
        return suppressed_destinations(self.boto_session)


class SnsAlarmPublisher:
    """``AlarmPublisher`` on one SNS topic."""

    def __init__(self, boto_session: boto3.Session, topic_arn: str) -> None:
        self.boto_session = boto_session
        self.topic_arn = topic_arn

    def publish(self, subject: str, message: str) -> None:
        self.boto_session.client("sns").publish(
            TopicArn=self.topic_arn, Subject=subject, Message=message
        )
