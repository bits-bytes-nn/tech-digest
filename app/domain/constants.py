from enum import Enum, auto

# Fallback project name for the Bedrock application-inference-profile name when
# EnvVars.PROJECT_NAME is unset (local runs and scripts).
DEFAULT_PROJECT_NAME: str = "tech-digest"

# Tag policy for an article, applied in two places: the feed parser (tags carried
# from an RSS entry) and the summarizer (tags the model emits). Both capped and
# defaulted identically, so the numbers live here rather than being restated as a
# ClassVar on each of the two config classes.
DEFAULT_TAGS: tuple[str, ...] = ("uncategorized",)
MAX_TAGS: int = 5


class AutoNamedEnum(str, Enum):
    @staticmethod
    def _generate_next_value_(
        name: str, start: int, count: int, last_values: list[str]
    ) -> str:
        return name.lower()


# Batch job lifetime limits. deploy_infra configures them on the queue and the
# job definition; run_batch's waiter derives how long to wait from them.
# The longest run seen is under 7 minutes; 90 per attempt leaves room for a week
# of heavy Bedrock throttling while a hung attempt still alerts the same morning.
BATCH_ATTEMPT_TIMEOUT_MINUTES: int = 90
# Two attempts = one retry, for infrastructure deaths (Spot reclaim, OOM).
BATCH_ATTEMPTS: int = 2
# Logged once when a run starts; the stack's missing-run alarm counts it. A
# start, not the end: scheduled starts fall in the same hour every week, end
# times do not, and a 7-day window evaluated hourly flaps on a later end.
RUN_STARTED_LOG_MARKER: str = "RUN_STARTED"
# A job that cannot be placed is cancelled after this long in RUNNABLE.
BATCH_RUNNABLE_LIMIT_MINUTES: int = 120


class EnvVars(str, Enum):
    # What the image was built from, stamped at synth (scripts/deploy_infra.py)
    # and logged in RUN_SUMMARY: the stage config ships inside the image but is
    # not in git, so its hash is the only record of which one ran.
    BUILD_COMMIT = "BUILD_COMMIT"
    BUILD_CONFIG_SHA256 = "BUILD_CONFIG_SHA256"
    CONFIG_FILE_SUFFIX = "CONFIG_FILE_SUFFIX"
    LANGCHAIN_API_KEY = "LANGCHAIN_API_KEY"
    LANGCHAIN_TRACING_V2 = "LANGCHAIN_TRACING_V2"
    LANGCHAIN_PROJECT = "LANGCHAIN_PROJECT"
    LOG_LEVEL = "LOG_LEVEL"
    # "false" skips the dated log file outside AWS. The test suite sets it, so a
    # test run no longer appends fake entries to the same file as real local runs.
    LOG_TO_FILE = "LOG_TO_FILE"
    # Identify the deployment for Bedrock cost attribution: they name this
    # project/stage's application inference profiles, which are what carry the
    # cost-allocation tags (see bedrock.application_profile_name).
    PROJECT_NAME = "PROJECT_NAME"
    STAGE = "STAGE"
    TOPIC_ARN = "TOPIC_ARN"


class FilteringCriteria(AutoNamedEnum):
    ALL = auto()
    AMAZON = auto()


class LanguageModelId(str, Enum):
    CLAUDE_V4_5_HAIKU = "anthropic.claude-haiku-4-5-20251001-v1:0"
    CLAUDE_V5_5_HAIKU = "anthropic.claude-haiku-5-5"
    CLAUDE_V4_6_SONNET = "anthropic.claude-sonnet-4-6"
    CLAUDE_V5_SONNET = "anthropic.claude-sonnet-5"
    CLAUDE_V5_5_SONNET = "anthropic.claude-sonnet-5-5"
    CLAUDE_V5_6_SONNET = "anthropic.claude-sonnet-5-6"
    CLAUDE_V4_5_OPUS = "anthropic.claude-opus-4-5-20251101-v1:0"
    CLAUDE_V4_6_OPUS = "anthropic.claude-opus-4-6-v1"
    CLAUDE_V4_7_OPUS = "anthropic.claude-opus-4-7"
    CLAUDE_V4_8_OPUS = "anthropic.claude-opus-4-8"
    CLAUDE_V5_OPUS = "anthropic.claude-opus-5"
    CLAUDE_V5_5_OPUS = "anthropic.claude-opus-5-5"
    CLAUDE_V5_6_OPUS = "anthropic.claude-opus-5-6"
    CLAUDE_V5_1_FABLE = "anthropic.claude-fable-5-1"
    CLAUDE_V5_2_FABLE = "anthropic.claude-fable-5-2"
    # OpenAI GPT-6 generation on Bedrock (Converse). Astra is the top tier, Sol the
    # general-purpose tier, Luna the low-cost tier for repeatable work at scale.
    GPT_6_3_ASTRA = "openai.gpt-6.3-astra"
    GPT_6_2_ASTRA = "openai.gpt-6.2-astra"
    GPT_6_2_SOL = "openai.gpt-6.2-sol"
    GPT_6_1_SOL = "openai.gpt-6.1-sol"
    GPT_6_1_TERRA = "openai.gpt-6.1-terra"
    GPT_6_SOL = "openai.gpt-6-sol"
    GPT_6_LUNA = "openai.gpt-6-luna"
    GPT_6_ASTRA = "openai.gpt-6-astra"
    # NOTE: add new models here


class LocalPaths(str, Enum):
    ARTICLES_DIR = "articles"
    ASSETS_DIR = "assets"
    INPUTS_DIR = "inputs"
    LOGS_DIR = "logs"
    OUTPUTS_DIR = "outputs"
    TEMPLATES_DIR = "templates"
    ARTICLE_FILE = "article.html"
    GREETING_FILE = "greeting.txt"
    LOGS_FILE = "logs.txt"
    RECIPIENTS_FILE = "recipients.txt"
    TEMPLATE_FILE = "template.html"


class SSMParams(str, Enum):
    BATCH_JOB_DEFINITION = "batch-job-definition"
    BATCH_JOB_QUEUE = "batch-job-queue"
    LANGCHAIN_API_KEY = "langchain-api-key"


class S3Paths(AutoNamedEnum):
    ARTICLES = auto()
    # Per-issue record of which recipients have already received it. Read and
    # written by the send loop so a retried run cannot deliver the same issue
    # twice — see delivery._delivery_ledger_key.
    DELIVERIES = auto()
    NEWSLETTERS = auto()
    RECIPIENTS = auto()


class AppConstants:
    NULL_STRING: str = "null"


# The language of the issue, in the <html lang> attribute and in the S3 names of
# archives and ledgers ("...-ko.html"), which older objects already carry.
ISSUE_LANGUAGE: str = "ko"
