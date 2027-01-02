# Changelog

Notable changes, newest first. Entries start in November 2026; earlier history is in the git log.
The incidents and measurements behind each rule are recorded in [docs/decisions.md](./docs/decisions.md).

- 2027-01-02: text that only looks like a tag (`<your-bucket>`, `n<k`) is shown instead of silently dropped.
  An issue S3 did not store is alerted. `vpc_id` without `subnet_ids` is refused. The dependency audit is a
  workflow of its own.
- 2027-01-02: `make deploy` refuses uncommitted changes and commits that are not on `main` or have not
  passed CI. An end-to-end test lays the mail out in Chrome at phone width.
- 2027-01-02: the written posts go to the renderer in memory instead of through JSON files, so a card can
  no longer be dropped on the way with only a log line. A feed entry without a title is skipped.
- 2027-01-02: choosing the posts and writing them are two services (`application/select.py`, `write.py`)
  joined in the pipeline; the prompts, the order and the mail are unchanged. design.md is rewritten as
  structure and reasons, and both READMEs say what a first deployment needs.
- 2027-01-02: `compare_summaries.py` is the one way to judge a change to the summaries; the rubric and
  `eval_summary_quality.py` are gone. `replay_filter.py compare` says where the live ranking call decides.
- 2027-01-02: one line registers a model, and only `config-template.yaml` names the defaults. Prompt caching,
  the InvokeModel path and five settings that every stage left at one value are gone; the requests to
  every model are unchanged.
- 2027-01-02: Korean text no longer breaks inside words, the whole "원문 보기" button can be tapped, tables
  are smaller on a phone, and the article itself is not listed as further reading. The plain-text part sets
  its titles off.
- 2027-01-02: model outages of up to half an hour delay the issue instead of costing it its top posts; the
  alerts name the error. A page that trickles in is given up after a minute.
- 2026-12-31: a rerun sends the issue that was already built to the readers still owed, instead of writing a
  new one; it no longer drops served readers from the ledger, and two runs of one issue cannot both mail
  the list. Unusable lines in the recipients file and a ledger that could not be written are reported.
- 2026-12-31: end-to-end tests run the real entry point against local blogs and AWS, in the working tree and
  inside the shipped image.
- 2026-12-28: the second pass over a summary checks it against its source instead of a style list. It was
  preferred over the unchecked draft on 16 of 23 articles and never lost; the style pass won 2.
- 2026-12-28: summaries have a 6,000-character limit and no minimum. `scripts/compare_summaries.py`
  judges two versions against the source; it preferred the shorter ones on 14 of 17 decided articles.
- 2026-12-28: the issue is Korean only. The English prompts, labels and the `--language` option are
  gone; the Korean output is unchanged.
- 2026-12-27: gaps readers and operators would hit.
  - Mail: wide tables scroll inside the card on a phone, long code no longer widens the message, and alt
    text is readable in dark mode with images blocked.
  - Crawl: pages served as Brotli are readable again; Amazon Science posts keep their figures.
  - Alerts: a week with nothing to ship and a feed that misses the start of the window are reported; a
    test send no longer counts for the missing-run alarm.
  - `app.run_batch` requires `--stage`; the runbook gains missed-issue and rollback procedures.
- 2026-12-27: Claude Sonnet 5.6 and Opus 5.6 are in the model catalog, and summaries move from
  Sonnet 5.5 to Sonnet 5.6. The Korean prompt now says which terms may stay in English. Opus 5.6
  and Fable 5.x need the account's Bedrock data retention mode `aws_review`, now set in us-west-2.
- 2026-12-20: Dependabot proposes digest updates of the Ubuntu 24.04 base only, not new releases;
  the CI image build retries once after a registry error (anonymous pulls from public.ecr.aws hit 429).
- 2026-12-19: review round 1.
  - Fix: the entry points log under the configured `app` logger; run as `python -m app.main`
    their INFO lines, `RUN_STARTED` included, were dropped.
  - Delivery: SES errors are masked in logs and alerts, an account-wide SES refusal stops the run,
    an empty recipient override reaches nobody, AWS calls have explicit timeouts.
  - Crawl: the SSRF guard refuses every non-global address and malformed redirects; a scraper whose
    in-window items all fail is FAILED.
  - Summaries: the shortener keeps code, tables and figures; an empty greeting ships the fixed intro;
    retries are jittered.
  - Infra: the schedule DLQ alarm fires on each new message; spend guard names carry the stage. CI
    installs Node for the infra tests and rebuilds the image without cache weekly; Dependabot
    watches the base image.
- 2026-12-19: tooling and operations aligned with the sibling repositories.
  - Dependencies are declared once, in `pyproject.toml`, and pinned by `uv.lock`; the image installs
    its hashed export `app/requirements.lock`. `requirements.txt` and `app/requirements.txt` are gone.
    The runtime set did not change.
  - The layer rule is enforced by import-linter contracts (`make imports`) instead of a custom AST
    test. `Makefile` holds the gate CI runs (`make check`); pre-commit runs its fast part plus gitleaks.
  - CI adds a Docker build with an offline import check and a full-history gitleaks scan; the
    dependency audit runs on the installed locked set.
  - New alarms: no run started in 7 days, a FAILED-job notice EventBridge could not deliver; the SNS
    topic accepts TLS only. `resources.monthly_budget_usd` adds a monthly budget and a cost anomaly
    monitor on the `Project` tag.
  - Each module logs through `logging.getLogger(__name__)`; log lines name the module.
  - Docs: `docs/CHANGELOG.md` is now `docs/decisions.md`, the runbook moved to `docs/operations.md`,
    README headings are plain and gain Development and Documentation sections, and `AGENTS.md`
    states the working rules.
- 2026-12-17: the filter runs on GPT-6.2 Sol (from GPT-6.1 Sol): equal on the labelled sets, fewer
  re-score flips and fewer output tokens on a prod replay. Claude Fable 5.2, GPT-6.2 Sol/Astra and
  GPT-6.3 Astra are registered; `put_inference_profiles.py --all-models` creates a tagged profile per
  registry model.
- 2026-12-17: editorial ranking breaks (score, impact) ties that exceed the remaining slots; a
  checklist review pass rewrites summaries that break the prompt's rules; launch-event keynote posts
  count as launches; CI audits dependencies weekly; run logs carry the build commit and config hash.
- 2026-11-15: score ties break by impact and an issue carries at most one post per product; quiet
  feeds log at INFO and the AWS ML blog is read through its post-type feeds.
- 2026-11-01: the code is split into `domain`, `application` and `adapters` behind ports, with one
  `app` import root; the Lambda deployment path is gone; email gains a plain-text part and an
  Outlook-safe layout; over-long summaries are shortened once; a run that reached nobody alerts.
