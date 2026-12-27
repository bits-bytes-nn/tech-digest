<div align="center">

# Weekly AI Tech Blog Digest

**An automated newsletter that curates, filters, summarizes, and emails the week's best AI/ML engineering posts.**

Powered by Amazon Bedrock (GPT-6.2 Sol filters, Claude summarizes) · orchestrated on AWS, defined with the CDK.

[![CI](https://github.com/bits-bytes-nn/tech-digest/actions/workflows/ci.yml/badge.svg)](https://github.com/bits-bytes-nn/tech-digest/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![AWS CDK](https://img.shields.io/badge/IaC-AWS%20CDK-orange)
![Bedrock](https://img.shields.io/badge/LLM-Amazon%20Bedrock-green)

[한국어 README](./README.ko.md) · [Operations guide (Korean)](./docs/operations.md) · [Design doc (Korean)](./docs/design.md)

![Newsletter Preview](./app/assets/newsletter.png)

</div>

---

## Features

- **AI-powered curation**. On Amazon Bedrock, GPT-6.2 Sol scores each post for
  relevance and Claude writes a structured, multi-section summary.
- **Multi-source aggregation**. pulls from about 15 tech blogs, all through RSS
  but one HTML scraper (AWS, Google, Meta, Microsoft, NVIDIA, and more), with
  SSRF-guarded requests and per-source health tracking.
- **Content quality gate**. drops posts whose visible text is too thin to
  summarize *before* they reach the LLM, so the digest never ships empty write-ups.
- **Skimmable cards**. every article leads with a one-sentence takeaway and a
  reading-time estimate, and the highest-scoring piece leads the issue.
- **Clip-budget aware**. mail clients truncate a message over \~100 KB. The
  summary length budget and the template's markup weight are both tuned to stay
  under it, and the build warns if an issue would be cut.
- **Crawl-health monitoring**. tracks every source's fetch status and alerts when
  one fails *or* stops offering anything to filter — a moved feed and a broken
  scraper look identical to a quiet blog otherwise, and most sources are
  legitimately empty in a normal week. A quiet blog never pages; an allow-list
  covers sources known to fail from AWS egress IPs, so the alarm stays actionable.
- **Managed infrastructure**. AWS Batch on EC2 Spot with an on-demand fallback,
  scheduled by EventBridge, defined as code with the AWS CDK.
- **Email templates**. responsive HTML templates with dark-mode support,
  per-source logos, score badges, captioned figures and fully localized chrome
  (KO/EN), delivered through Amazon SES.
- **Idempotent delivery**. a per-issue ledger in S3 records which recipients an
  issue has reached, so a retried run — a Spot reclaim, an OOM — serves only the
  readers who were not yet served instead of delivering the whole issue twice.
- **Measured, not guessed**. two rubric harnesses steer tuning instead of taste:
  one scores the *filter* (does the right article get picked?) and one scores the
  *output* (is the write-up any good?). Every output check is deterministic and
  maps onto a specific prompt rule, so a low score says which instruction to fix.
- **Reproducible builds**. base images pinned by digest, and every Python
  dependency, transitive ones included, pinned by `uv.lock`: CI and the image
  install the same hashed set, so the suite tests exactly what ships.
- **Attributable cost**. on-demand Bedrock carries no taggable resource, so the
  pipeline invokes through tagged application inference profiles and logs token
  usage per pipeline stage.

---

## How it works

**AWS architecture** — infrastructure & data flow:

![AWS architecture diagram](./docs/diagrams/aws-architecture.png)

**Processing pipeline** — ingestion → delivery:

![Processing pipeline diagram](./docs/diagrams/pipeline-flow.png)

---

## Architecture

### Core components

The code under `app/` has three layers: `domain/` holds the rules with no I/O,
`application/` the services written against the interfaces in
`application/ports.py`, and `adapters/` the code that talks to Bedrock, AWS, the
web and the templates. Dependencies point inward, `main.py` wires the layers
together, and import-linter contracts (`make imports`) check the rule
([design.md §3](./docs/design.md#3-저장소-구조)).

| Module | Responsibility |
| --- | --- |
| `adapters/feeds.py` | RSS parsing + HTML scraping (BeautifulSoup4), per-source health tracking |
| `application/summarize.py` | Content gate → relevance filter → rank/cap (editorial tie call) → summarize → review → shorten; every step but the gate on Bedrock |
| `adapters/bedrock.py` | Bedrock model capability registry + LangChain chat-model construction, cost-attribution profiles |
| `domain/quality_metrics.py` | Deterministic output-quality rubric (pure functions) |
| `domain/eval_metrics.py` | Filtering-score metrics (pure functions) |
| `adapters/rendering.py` | HTML generation with Jinja2 (responsive, dark-mode, localized, size-checked) |
| `adapters/aws.py` | S3, SES, SNS, SSM, and Batch operations |

### Pipeline

```
collect → gate → filter → rank → summarize → greet → render → deliver
```

### Infrastructure

- **Batch**. runs the pipeline container on EC2, Spot first and on-demand as the fallback.
- **EventBridge**. scheduled execution (template default: Fridays 01:00 UTC; prod runs Saturdays).
- **S3**. the recipient list, generated newsletters, and the delivery ledger (the stage
  config is baked into the image).
- **CloudWatch**. alarms on a week with no run, a dropped schedule trigger and an
  undelivered failure notice; an optional monthly budget and cost anomaly monitor.
- **SSM Parameter Store**. LangChain API key (a SecureString you put yourself) and Batch
  queue/definition names.
- **SES**. newsletter delivery. **SNS** — alerts, sent only when something goes wrong.
- **Bedrock (us-west-2)**. GPT-6.2 Sol (filter, editorial tie ranking), Claude Sonnet 5.6
  (summarize, review, shortening), Claude Haiku 5.5 (greeting, title casing and output
  repair). Calls go through the Bedrock Runtime Converse/InvokeModel APIs. Any model in the `LanguageModelId`
  catalog in [`app/domain/constants.py`](./app/domain/constants.py) is selectable per
  stage, including OpenAI GPT-6 models; per-model request rules (thinking
  off-switches, effort, the GPT dialect) are in design.md §8.

---

## Tech Stack

- **Language / IaC:** Python 3.12+, AWS CDK, Docker
- **AI:** Amazon Bedrock, LangChain
- **Scraping:** Feedparser, BeautifulSoup4
- **Rendering / config:** Jinja2, Pydantic, YAML

---

## Configuration

Copy `app/configs/config-template.yaml` to `app/configs/config-{stage}.yaml` (e.g.
`config-dev.yaml`) and fill in `s3_bucket_name` and `sender`; the template documents every
key. The excerpt below shows the keys most often changed; the four top-level sections map
to the Pydantic models in [`app/configs/config.py`](./app/configs/config.py):

```yaml
resources:
  project_name: tech-digest
  stage: dev
  cron_expression: "cron(0 1 ? * 6 *)"   # Fridays 01:00 UTC (EventBridge: 1 = SUN)

scraping:
  min_content_length: 600                # drop posts thinner than this (visible chars)
  expected_flaky_urls: []                # URL substrings whose failures are reported, not alerted
  rss_urls:
    - "https://aws.amazon.com/blogs/machine-learning/feed/"
    - "https://www.amazon.science/index.rss"

summarization:
  filtering_model_id: openai.gpt-6.2-sol
  summarization_model_id: anthropic.claude-sonnet-5-6
  greeting_model_id: anthropic.claude-haiku-5-5
  min_score: 0.75                        # keep posts scoring >= this
  max_posts: 3                           # 5 needs the KO budget tightened to ~4,000 chars (design.md §9)
  max_per_source: 2                      # optional diversity cap; unfilled slots are
                                         # backfilled, so it never shrinks the issue
  # max_per_product: 1                   # the same cap per product the filter names;
                                         # for a digest whose posts share one source
  editorial_ranking: true                # one extra call orders posts tied at the cut
  review_summaries: true                 # a second pass checks each summary's final-check list

newsletter:
  sender: "your-verified-sender@example.com"
  header_title: "Weekly AI Tech Blog Digest"
```

> Model IDs come from the `LanguageModelId` catalog in
> [`app/domain/constants.py`](./app/domain/constants.py).

---

## Usage

### Deploy infrastructure

```bash
# deploy_infra.py is the CDK app; it only synthesizes and makes no AWS call.
# `cdk deploy` deploys it to the account --profile reaches.
# For LangSmith tracing, set resources.langchain_tracing and put the key yourself
# as the SSM SecureString /<project>/<stage>/langchain-api-key.
CONFIG_FILE_SUFFIX=dev npx aws-cdk@2.1139.0 deploy NewsletterDevStack --profile <aws-profile>
CONFIG_FILE_SUFFIX=prod npx aws-cdk@2.1139.0 deploy NewsletterProdStack --profile <aws-profile>
uv run python scripts/put_inference_profiles.py --stage dev   # once per account/stage
# --all-models: a profile for every registry model, so a model switch is tagged at once
```

### Bedrock cost attribution

On-demand Bedrock usage carries no taggable resource, so
`scripts/put_inference_profiles.py` creates a tagged (`Project`/`Stage`) application
inference profile per configured model (`--all-models`: per registry model), and model
resolution prefers it. A missing
profile falls back to the system-defined id. Each call also logs
`LLM usage stage=... model=... input=... output=...` per pipeline stage.

- Activate the `Project` cost allocation tag under **Billing → Cost allocation tags**
  (takes up to 24h, not retroactive).

See [design.md §8](./docs/design.md#8-bedrock-모델-팩토리-appadaptersbedrockpy--배치-처리-appapplicationllm_batchingpy) for details.

### Run locally

```bash
# Install the locked environment (uv; dev tools and the CDK included)
make install

# Configure environment
cp .env.template .env        # then edit .env

# Generate and send a digest for a given week
uv run python -m app.main --end-date <last-saturday> --recipients you@example.com

# Or submit it as a Batch job
uv run python -m app.run_batch --stage dev --end-date <last-saturday> --language ko --recipients you@example.com
```

`--recipients` sends only to the addresses given and neither reads nor writes the
delivery ledger. If none of them is a valid address, `run_batch.py` exits with an
error rather than falling back to the full recipients list.

## Development

```bash
make install                 # uv sync --frozen --extra dev, plus the pre-commit hooks
make check                   # the CI gate: lock files, ruff, mypy, import contracts,
                             # the offline test suite with coverage, the filter eval dry run
make lock                    # after editing dependencies in pyproject.toml

# Output-quality rubric over a generated run: deterministic, offline and free
# (--regenerate makes Bedrock calls). Each dimension maps onto one prompt rule;
# dimensions and scoring are in design.md §10. --compare diffs two runs.
uv run python scripts/eval_summary_quality.py --date 2026-08-19
uv run python scripts/eval_summary_quality.py --compare 2026-08-18 2026-08-19

# A/B a prompt edit on identical input: re-summarize a past run's stored articles
# with the current prompt and diff the rubric. COSTS MONEY (one call per article).
uv run python scripts/eval_summary_quality.py --regenerate 2026-08-19

# Filter eval set: a free dry run (CI runs it), or live with a gate of on-anchor
# 99%, min_score decision >= 90% and included-topic recall >= 75% (COSTS MONEY).
# --model scores with another filter model, to compare candidates on the same set.
uv run python scripts/eval_filtering.py --eval-set amazon
uv run python scripts/eval_filtering.py --eval-set amazon --live --stage prod

# Judge a filter-rubric edit on real candidates, without labels: freeze recent
# weeks' candidates, score them before and after the edit (COSTS MONEY), and list
# the posts whose line-up changed. The full recipe is in the script's docstring.
uv run python scripts/replay_filter.py collect --stage prod --weeks 6
uv run python scripts/replay_filter.py score --stage prod --label before   # then edit
uv run python scripts/replay_filter.py score --stage prod --label after
uv run python scripts/replay_filter.py compare --stage prod before after
```

Dependencies are declared once, in `pyproject.toml`; `uv.lock` pins them and
`app/requirements.lock` is its hashed export for the image. CI runs `make check`, a
dependency audit, `cdk synth`, a Docker build with an offline import check and a
gitleaks scan on pushes to `main`, on every pull request and weekly
([`ci.yml`](./.github/workflows/ci.yml)); `workflow-lint.yml` runs actionlint.
The output-quality rubric needs a generated run, so it is run by hand.

---

## Documentation

- [docs/design.md](./docs/design.md): how each part works and why (Korean).
- [docs/operations.md](./docs/operations.md): deploy, alarms and runbook (Korean).
- [docs/decisions.md](./docs/decisions.md): the incidents and measurements behind the rules (Korean).
- [CHANGELOG.md](./CHANGELOG.md): notable changes, newest first.
- [AGENTS.md](./AGENTS.md): working rules for this repository.

---

## License

MIT
