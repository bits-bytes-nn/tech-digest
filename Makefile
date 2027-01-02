# The checks CI runs, in one place. `make check` is the whole gate.
CDK_VERSION := 2.1139.0

.PHONY: install check lint format typecheck imports test eval-dry-run lock lock-check synth \
	deploy-check deploy

install:
	uv sync --frozen --extra dev
	uv run pre-commit install

check: lock-check lint typecheck imports test eval-dry-run

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy app scripts

imports:
	uv run lint-imports

test:
	COVERAGE_CORE=sysmon uv run pytest --cov --cov-report=term-missing --cov-report=xml

# The filter eval's wiring, without a model call (no AWS, no cost).
eval-dry-run:
	uv run python scripts/eval_filtering.py --eval-set all
	uv run python scripts/eval_filtering.py --eval-set amazon

# The image's build context is app/, so it installs this export of uv.lock.
lock:
	uv lock
	uv export --frozen --no-dev --no-emit-project --no-header --output-file app/requirements.lock

lock-check:
	uv lock --check
	uv export --frozen --no-dev --no-emit-project --no-header --quiet | diff -q - app/requirements.lock >/dev/null \
		|| { echo "app/requirements.lock is stale: run 'make lock'"; exit 1; }

# Offline synth: dummy account and AZs, the tracked CI config, and no AWS
# credentials from the shell (the CLI would otherwise look up the real account).
synth:
	env -u AWS_PROFILE -u AWS_ACCESS_KEY_ID -u AWS_SECRET_ACCESS_KEY -u AWS_SESSION_TOKEN \
		AWS_CONFIG_FILE=/dev/null AWS_SHARED_CREDENTIALS_FILE=/dev/null \
		CDK_DEFAULT_ACCOUNT=111111111111 CDK_DEFAULT_REGION=ap-northeast-2 CDK_SYNTH_DUMMY_AZS=1 \
		JSII_SILENCE_WARNING_UNTESTED_NODE_VERSION=1 CONFIG_FILE_SUFFIX=ci-batch \
		npx --yes aws-cdk@$(CDK_VERSION) synth --quiet

# Only a commit of main that CI passed is deployed; an older one is a rollback.
deploy-check:
	@test -z "$$(git status --porcelain)" || { echo "uncommitted changes"; exit 1; }
	@git fetch --quiet origin main
	@git merge-base --is-ancestor HEAD origin/main || { echo "HEAD is not on main"; exit 1; }
	@gh run list --workflow ci.yml --commit "$$(git rev-parse HEAD)" \
		--json conclusion --jq '.[].conclusion' | grep -qx success \
		|| { echo "CI has not passed on this commit"; exit 1; }

# make deploy STAGE=prod PROFILE=<aws-profile>
STACK_dev := NewsletterDevStack
STACK_prod := NewsletterProdStack
deploy: deploy-check
	@test -n "$(STACK_$(STAGE))" || { echo "STAGE must be dev or prod"; exit 1; }
	@test -n "$(PROFILE)" || { echo "PROFILE is required"; exit 1; }
	CONFIG_FILE_SUFFIX=$(STAGE) npx --yes aws-cdk@$(CDK_VERSION) deploy $(STACK_$(STAGE)) --profile $(PROFILE)
