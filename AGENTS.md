# Working on tech-digest

A weekly AWS Batch job that crawls AI/ML engineering blogs, filters and summarizes the week's posts on
Amazon Bedrock and mails the issue through SES. README.md says how to run it, docs/design.md how each
part works, docs/operations.md how to deploy and respond to alarms.

## Layout and rules

- `app/domain` holds rules with no I/O, `app/application` the services written against
  `application/ports.py`, `app/adapters` the code that talks to Bedrock, AWS, HTTP and templates.
  `app/main.py` wires them. The direction is enforced by `[tool.importlinter]` (`make imports`); add a
  port instead of an exception.
- Model ids live in `app/domain/constants.py` and their capabilities in the registry in
  `app/adapters/bedrock.py`; a stage picks models in its config only.
- Retries are owned by the services' retry decorator (`application/llm_batching.py`) and the HTTP
  layer; do not add a second retry around them.
- Deterministic code parses, validates, counts and decides; the model judges relevance and writes.
  A malformed model answer gets a bounded repair; a weak answer is not retried with the same prompt.

## Commands

- `make install` once, `make check` before a push (the CI gate), `make lock` after editing
  dependencies in `pyproject.toml`, `make synth` for an offline CDK synth.
- Live evals (`scripts/eval_filtering.py --live`, `replay_filter.py score`,
  `eval_summary_quality.py --regenerate`) call Bedrock and cost money.

## Code

- Python 3.12, ruff (lint and format), mypy, pytest. Type hints on public functions.
- One logger per module: `logger = logging.getLogger(__name__)`, `%`-style arguments. Mask email
  addresses with `domain.text.mask_email` before logging them.
- Comments say why, not what. The incident or measurement behind a rule goes in
  docs/decisions.md, not in a dated comment.
- A behaviour change comes with a test at the lowest layer that shows it; tests never touch the
  network (`no_network` fixture).

## Safety

- Test mail goes only to your own address with `--recipients`, which skips the delivery ledger.
  Never send a test to the list, and in prod use an end date that is not an issue already sent:
  the upload overwrites that issue's archive.
- `main` is branch-protected: open a PR; the owner merges (rebase). Deploys run `cdk deploy` from the
  local tree, so commit first.
- Stage configs (`app/configs/config-<stage>.yaml`) and recipient lists are gitignored and hold real
  addresses and ARNs. Never commit or print them.

## Docs

Update README.md and README.ko.md together (same headings), design.md and operations.md with the
code, a dated line in CHANGELOG.md for a notable change, and docs/decisions.md for the reason. Do
not write test counts, coverage figures or dependency counts into docs.
