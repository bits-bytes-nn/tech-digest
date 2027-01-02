"""The container's entry point and the composition root.

``handler`` builds one adapter per outside system and hands them to the
application services; nothing else in ``app`` constructs an adapter.
"""

import argparse
import functools
import logging
import os
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import boto3
import botocore.session
from botocore.config import Config as BotocoreConfig

from app.adapters.aws import (
    S3ObjectStore,
    SesMailer,
    SnsAlarmPublisher,
    get_ssm_param_value,
)
from app.adapters.bedrock import BedrockLanguageModelFactory
from app.adapters.feeds import PostCollector
from app.adapters.http import probe_email_image
from app.adapters.rendering import NewsletterBuilder
from app.application.alerts import (
    maybe_send_clipped_newsletter_alert,
    maybe_send_delivery_alert,
    maybe_send_model_failure_alert,
    send_crawl_health_alert,
    send_empty_digest_alert,
    send_failure_notification,
    send_no_recipients_alert,
    send_unarchived_issue_alert,
)
from app.application.delivery import (
    DeliveryOutcome,
    process_newsletter_emails,
    stored_issue,
)
from app.application.pipeline import (
    fetch_and_filter_posts,
    log_run_summary,
    process_posts_and_create_newsletter,
)
from app.configs import Config
from app.domain.constants import (
    RUN_STARTED_LOG_MARKER,
    AppConstants,
    EnvVars,
    LocalPaths,
    SSMParams,
)
from app.domain.crawl import CrawlReport
from app.domain.errors import ObjectChanged
from app.domain.post import issue_date
from app.domain.text import mask_emails
from app.logger import is_running_in_aws
from app.paths import APP_DIR, REPO_ROOT

# Named, not __name__: run as `python -m app.main` the module is "__main__",
# whose logger is not a child of the configured "app" logger, so INFO is lost.
logger = logging.getLogger("app.main")

ROOT_DIR: Path = Path("/tmp") if is_running_in_aws() else REPO_ROOT


def _boto_sessions(config: Config) -> tuple[boto3.Session, boto3.Session]:
    """(default-region session, Bedrock-region session) for this run.

    In AWS the container's job role supplies credentials, so no profile is named:
    the stage configs set ``profile_name`` for local runs, and that profile does
    not exist inside the container.
    """
    profile = None if is_running_in_aws() else config.resources.profile_name
    # S3, SES, SNS and SSM calls are small: bound them explicitly instead of the
    # 60 s connect/read defaults. The Bedrock session keeps its own client
    # settings (long reads while a model thinks).
    aws_calls = botocore.session.get_session()
    aws_calls.set_default_client_config(
        BotocoreConfig(
            connect_timeout=5,
            read_timeout=30,
            # max_attempts counts retries: four attempts in all.
            retries={"mode": "standard", "max_attempts": 3},
        )
    )
    return (
        boto3.Session(
            region_name=config.resources.default_region_name,
            profile_name=profile,
            botocore_session=aws_calls,
        ),
        boto3.Session(
            region_name=config.resources.bedrock_region_name, profile_name=profile
        ),
    )


def handler(event: dict[str, Any], context: Any) -> dict[str, int | str]:
    config = Config.load()
    default_boto_session, bedrock_boto_session = _boto_sessions(config)
    # Each stage that calls a model builds its own client, and only when it
    # runs: a run with nothing to summarize never creates one.
    models = functools.partial(
        BedrockLanguageModelFactory, boto_session=bedrock_boto_session
    )
    try:
        _setup_aws_env(config, default_boto_session)
        end_date_str = event.get("END_DATE")
        recipients = event.get("RECIPIENTS")
        # Only a run for the list counts for the missing-run alarm: a test send
        # would hide a missed issue for the next seven days.
        logger.info(
            "%s end_date=%s",
            RUN_STARTED_LOG_MARKER if recipients is None else "Test run started",
            end_date_str or "default",
        )
        topic_arn = os.environ.get(EnvVars.TOPIC_ARN.value)
        # Alarms are published from AWS only, and only to a configured topic.
        alarms = (
            SnsAlarmPublisher(default_boto_session, topic_arn)
            if is_running_in_aws() and topic_arn
            else None
        )
        store = S3ObjectStore(default_boto_session, config.resources.s3_bucket_name)
        date_suffix = issue_date(end_date_str).strftime("%Y-%m-%d")
        crawl_report = None
        newsletter_path = (
            stored_issue(config, store, date_suffix, ROOT_DIR)
            if recipients is None
            else None
        )
        if newsletter_path:
            logger.info("The issue of %s is already built; sending it.", date_suffix)
        else:
            newsletter_path, crawl_report = _build_issue(
                config, models, store, alarms, end_date_str, recipients is not None
            )
        if not newsletter_path:
            return {"statusCode": 200, "body": "No posts found to process."}
        if config.newsletter.send_emails:
            outcome = process_newsletter_emails(
                newsletter_path,
                date_suffix,
                config,
                store,
                SesMailer(default_boto_session),
                ROOT_DIR,
                None if recipients is None else recipients.split(","),
            )
            _report_delivery(config, alarms, crawl_report, outcome)
        return {"statusCode": 200, "body": "Newsletter processed successfully"}
    except Exception as e:
        # An SES or S3 error message can carry a recipient's address.
        error = mask_emails(str(e))
        # The traceback, masked too: exc_info would print the chained
        # ClientError's message as it came, address included.
        logger.error(
            "An error occurred: %s\n%s",
            error,
            mask_emails("".join(traceback.format_exception(e))),
        )
        topic_arn = os.environ.get(EnvVars.TOPIC_ARN.value)
        if is_running_in_aws() and topic_arn:
            send_failure_notification(
                SnsAlarmPublisher(default_boto_session, topic_arn),
                config.resources.project_name,
                error,
            )
        return {"statusCode": 500, "body": f"An error occurred: {error}"}


def _build_issue(
    config: Config,
    models: Callable[[], BedrockLanguageModelFactory],
    store: S3ObjectStore,
    alarms: SnsAlarmPublisher | None,
    end_date_str: str | None,
    test_run: bool,
) -> tuple[Path | None, CrawlReport]:
    """Crawl, write and store the issue; None if there is nothing to ship."""
    project = config.resources.project_name
    posts, date_suffix, filtered_out_posts, crawl_report = fetch_and_filter_posts(
        config,
        PostCollector.from_urls,
        models,
        probe_email_image,
        end_date_str=end_date_str,
    )
    log_run_summary(
        crawl_report,
        posts,
        filtered_out_posts,
        build={
            var.value: os.environ.get(var.value, "")
            for var in (EnvVars.BUILD_COMMIT, EnvVars.BUILD_CONFIG_SHA256)
        },
    )
    if alarms and crawl_report.unhealthy:
        send_crawl_health_alert(
            alarms, project, crawl_report, config.scraping.expected_flaky_urls
        )
    if not posts:
        if alarms:
            send_empty_digest_alert(alarms, project, crawl_report, filtered_out_posts)
        logger.info("No posts to process. Exiting gracefully.")
        return None, crawl_report
    if alarms:
        maybe_send_model_failure_alert(alarms, project, posts, filtered_out_posts)
    try:
        newsletter_path, archived = process_posts_and_create_newsletter(
            posts,
            date_suffix,
            config,
            store,
            models,
            functools.partial(_newsletter_builder, config),
            ROOT_DIR,
            test_run=test_run,
        )
    except ObjectChanged:
        logger.warning("Another run stored this issue first; sending that one.")
        stored = stored_issue(config, store, date_suffix, ROOT_DIR)
        if stored is None:
            raise
        newsletter_path, archived = stored, True
    if alarms:
        if not archived and not test_run:
            send_unarchived_issue_alert(alarms, project, date_suffix)
        maybe_send_clipped_newsletter_alert(
            alarms, project, newsletter_path, len(posts)
        )
    return newsletter_path, crawl_report


def _report_delivery(
    config: Config,
    alarms: SnsAlarmPublisher | None,
    crawl_report: CrawlReport | None,
    outcome: DeliveryOutcome,
) -> None:
    # Everyone was served earlier, apart from addresses SES suppresses.
    complete = (
        outcome.skipped > 0 and outcome.skipped + outcome.suppressed == outcome.resolved
    )
    if complete:
        # Not a failure and not alarm-worthy: the ledger did its job.
        logger.info(
            "All %d recipient(s) had already received this issue; nothing was sent.",
            outcome.skipped,
        )
    if not alarms:
        return
    if not outcome.attempted and not complete:
        # Nobody to send to: no recipient resolved, or every one not already served
        # is on the SES suppression list. The delivery alert keys on failed sends
        # and there are none, so without this the issue is built and never sent
        # while the run returns 200.
        send_no_recipients_alert(alarms, config, crawl_report, outcome)
    maybe_send_delivery_alert(
        alarms, config.resources.project_name, outcome, crawl_report
    )


def _newsletter_builder(config: Config, outputs_dir: Path) -> NewsletterBuilder:
    """The renderer with this deployment's templates and logos."""
    return NewsletterBuilder(
        outputs_dir,
        APP_DIR / LocalPaths.TEMPLATES_DIR.value,
        logos=config.newsletter.logos,
    )


def _setup_aws_env(config: Config, boto_session: boto3.Session) -> None:
    # The key is a third-party credential: with tracing off nothing reads it,
    # so it is not fetched into the environment at all.
    if not (is_running_in_aws() and config.resources.langchain_tracing):
        return
    try:
        base_path = f"/{config.resources.project_name}/{config.resources.stage}"
        param_name = f"{base_path}/{SSMParams.LANGCHAIN_API_KEY.value}"
        param_value = get_ssm_param_value(boto_session, param_name)
        if param_value:
            os.environ[EnvVars.LANGCHAIN_API_KEY.value] = param_value
            logger.info(
                "Set environment variable '%s' from SSM",
                EnvVars.LANGCHAIN_API_KEY.value,
            )
    except Exception as e:
        logger.error("Failed to get an API key from SSM: %s", e)


def cli(argv: list[str] | None = None) -> int:
    """Parse the container's arguments, run the handler, return the exit code."""
    parser = argparse.ArgumentParser(
        description="Tech Digest: Generate and send AI/ML tech blog digest newsletter"
    )
    parser.add_argument(
        "--end-date", type=str, default=None, help="Base date for newsletter content"
    )
    parser.add_argument(
        "--recipients",
        type=str,
        nargs="+",
        default=None,
        help="List of recipient email addresses",
    )
    args = parser.parse_args(argv)
    event = {
        "END_DATE": (
            args.end_date
            if args.end_date and args.end_date.lower() != AppConstants.NULL_STRING
            else None
        ),
        "RECIPIENTS": None,
    }
    if args.recipients and args.recipients[0].lower() != AppConstants.NULL_STRING:
        event["RECIPIENTS"] = ",".join(args.recipients)
    logger.info(
        "Processing newsletter with end_date='%s', recipients='%s'",
        event["END_DATE"] or "",
        mask_emails(event["RECIPIENTS"] or ""),
    )
    result = handler(event, None)
    # A process reports failure only through its exit code, which is all Batch
    # retries and the FAILED-state alarm can see.
    return 0 if int(result["statusCode"]) < 400 else 1


if __name__ == "__main__":
    sys.exit(cli())
