"""Amazon Bedrock models: what each accepts, and the factory that builds the chat model
a pipeline step calls."""

import logging
import os
import re
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import boto3
from botocore.config import Config as BotoConfig
from langchain_aws import ChatBedrockConverse
from langchain_core.callbacks import BaseCallbackHandler

from app.domain.constants import DEFAULT_PROJECT_NAME, EnvVars, LanguageModelId

logger = logging.getLogger(__name__)


class TokenUsageLogger(BaseCallbackHandler):
    """Log every LLM call's token usage, tagged with the pipeline stage.

    Cost Explorer bills per MODEL, not per stage. Filtering, summarization and the
    output-fixing repair all run on the same model, so a bill of "Sonnet 5: 4.7M
    input tokens" cannot be attributed to a stage — and filtering (one call per
    collected post, each carrying a full article) is a very different shape from
    summarization (a handful of calls). Any optimisation without this is a guess.

    Best-effort by construction: a callback must never be able to fail a
    generation, so every read is defensive.
    """

    def __init__(self, stage: str, model_id: str) -> None:
        self.stage = stage
        self.model_id = model_id

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        try:
            usage: dict[str, Any] = {}
            for generations in getattr(response, "generations", []) or []:
                for generation in generations or []:
                    message = getattr(generation, "message", None)
                    meta = getattr(message, "usage_metadata", None)
                    if meta:
                        usage = dict(meta)
            if not usage:
                usage = (getattr(response, "llm_output", None) or {}).get(
                    "usage", {}
                ) or {}
            if not usage:
                return
            details = usage.get("input_token_details") or {}
            logger.info(
                "LLM usage stage=%s model=%s input=%s output=%s "
                "cache_read=%s cache_write=%s",
                self.stage,
                self.model_id,
                usage.get("input_tokens"),
                usage.get("output_tokens"),
                details.get("cache_read"),
                details.get("cache_creation"),
            )
        except Exception:  # pragma: no cover - telemetry must never break a call
            logger.debug("Could not read LLM usage metadata", exc_info=True)


@dataclass(frozen=True)
class RequestContract:
    """What a family of models accepts in a Converse request.

    Measured by calling each model (docs/decisions.md); a model that breaks its
    contract answers every call with a ValidationException, and the issue is lost.
    """

    provider: Literal["anthropic", "openai"]
    #: Whether ``temperature`` is accepted. Claude since Opus 4.7 and GPT reject it.
    sampling: bool = False
    #: "budget" takes ``thinking.budget_tokens``; "adaptive" rejects it and is steered
    #: by effort alone.
    thinking: Literal["budget", "adaptive"] = "adaptive"
    #: The model reasons when the request does not mention thinking, so leaving the
    #: field out does not turn it off.
    thinks_unasked: bool = True
    #: The value that turns thinking off, or None if nothing does; effort is then the
    #: only control left.
    off: str | None = None


CLAUDE_BUDGET = RequestContract(
    "anthropic", sampling=True, thinking="budget", thinks_unasked=False
)
CLAUDE_ADAPTIVE = RequestContract("anthropic", thinks_unasked=False)
CLAUDE_5 = RequestContract("anthropic", off="disabled")
CLAUDE_5_5_SONNET = RequestContract("anthropic", off="between_tools")
CLAUDE_ALWAYS_THINKS = RequestContract("anthropic")
GPT = RequestContract("openai")
GPT_CAN_STOP = RequestContract("openai", off="none")

# One line per model. Fable and Opus 5.6 answer only while the account's Bedrock data
# retention mode in the calling region is aws_review (docs/operations.md). GPT-6.3
# Astra has no token quota in the probing account; its contract is assumed.
MODEL_CONTRACTS: dict[LanguageModelId, RequestContract] = {
    LanguageModelId.CLAUDE_V4_5_HAIKU: CLAUDE_BUDGET,
    LanguageModelId.CLAUDE_V4_6_SONNET: CLAUDE_BUDGET,
    LanguageModelId.CLAUDE_V5_SONNET: CLAUDE_5,
    LanguageModelId.CLAUDE_V4_5_OPUS: CLAUDE_BUDGET,
    LanguageModelId.CLAUDE_V4_6_OPUS: CLAUDE_BUDGET,
    LanguageModelId.CLAUDE_V4_7_OPUS: CLAUDE_ADAPTIVE,
    LanguageModelId.CLAUDE_V4_8_OPUS: CLAUDE_ADAPTIVE,
    LanguageModelId.CLAUDE_V5_OPUS: CLAUDE_5,
    LanguageModelId.CLAUDE_V5_5_HAIKU: CLAUDE_5,
    LanguageModelId.CLAUDE_V5_5_SONNET: CLAUDE_5_5_SONNET,
    LanguageModelId.CLAUDE_V5_5_OPUS: CLAUDE_ALWAYS_THINKS,
    LanguageModelId.CLAUDE_V5_6_SONNET: CLAUDE_ALWAYS_THINKS,
    LanguageModelId.CLAUDE_V5_6_OPUS: CLAUDE_ALWAYS_THINKS,
    LanguageModelId.CLAUDE_V5_1_FABLE: CLAUDE_ALWAYS_THINKS,
    LanguageModelId.CLAUDE_V5_2_FABLE: CLAUDE_ALWAYS_THINKS,
    LanguageModelId.GPT_6_3_ASTRA: GPT,
    LanguageModelId.GPT_6_2_ASTRA: GPT,
    LanguageModelId.GPT_6_2_SOL: GPT,
    LanguageModelId.GPT_6_1_SOL: GPT,
    LanguageModelId.GPT_6_1_TERRA: GPT_CAN_STOP,
    LanguageModelId.GPT_6_SOL: GPT_CAN_STOP,
    LanguageModelId.GPT_6_LUNA: GPT_CAN_STOP,
    LanguageModelId.GPT_6_ASTRA: GPT,
}


class BedrockCrossRegionModelHelper:
    # The system-defined inference-profile catalog is static for a run, and a
    # single newsletter run resolves several models (filter, summarizer, fixing,
    # greeter). Cache the available-profile set per region so we issue ONE
    # list_inference_profiles call instead of ~2 per model — cutting redundant
    # large API round-trips and throttling exposure on the critical path. Only
    # SUCCESSFUL listings are cached (a transient failure must not be pinned).
    _profile_set_cache: ClassVar[dict[str, frozenset[str]]] = {}
    # (region, profile_name) -> ARN, or "" for "looked up, does not exist". The
    # negative entry matters: without it every model build re-lists APPLICATION
    # profiles just to rediscover that none are provisioned.
    _application_profile_cache: ClassVar[dict[tuple[str, str], str]] = {}

    @classmethod
    def get_cross_region_model_id(
        cls,
        boto_session: boto3.Session,
        model_id: LanguageModelId,
        region_name: str,
    ) -> str:
        try:
            profiles = cls._get_available_profiles(boto_session, region_name)
        except Exception as e:
            # Listing failed (throttle, missing bedrock:ListInferenceProfiles).
            # Fall back to the bare id so on-demand-capable models still work;
            # profile-only models will surface a clear error at invoke time.
            logger.warning(
                "Could not list inference profiles for '%s' in %s (%s); "
                "falling back to the bare model id. If this is a profile-only "
                "model (e.g. Sonnet 5), the invoke will fail — check "
                "bedrock:ListInferenceProfiles permission / throttling.",
                model_id.value,
                region_name,
                e,
            )
            return model_id.value

        resolved = model_id.value
        for is_global in (True, False):
            candidate = cls._build_cross_region_model_id(
                model_id, region_name, is_global=is_global
            )
            if candidate in profiles:
                logger.debug("Using cross-region model: '%s'", candidate)
                resolved = candidate
                break
        else:
            logger.debug(
                "Cross-region profiles not available, using standard model: '%s'",
                model_id.value,
            )
        # Prefer this project's APPLICATION inference profile when one exists. It
        # is the only way on-demand Bedrock token spend carries a cost-allocation
        # tag — InvokeModel has no taggable resource behind it otherwise — and this
        # account bills several workloads against the same Claude models.
        return cls._application_profile_arn(
            boto_session, model_id, region_name, resolved
        )

    @staticmethod
    def application_profile_name(model_id: LanguageModelId) -> str:
        """Deterministic name for this project/stage's application inference
        profile for a model. Shared by the resolver and
        ``scripts/put_inference_profiles.py`` so the two cannot drift."""
        project = os.getenv(EnvVars.PROJECT_NAME.value, DEFAULT_PROJECT_NAME)
        stage = os.getenv(
            EnvVars.STAGE.value,
            os.getenv(EnvVars.CONFIG_FILE_SUFFIX.value, "dev"),
        )
        slug = re.sub(r"[^A-Za-z0-9]+", "-", model_id.value).strip("-")
        return f"{project}-{stage}-{slug}"

    @classmethod
    def _application_profile_arn(
        cls,
        boto_session: boto3.Session,
        model_id: LanguageModelId,
        region_name: str,
        fallback: str,
    ) -> str:
        """ARN of this project's application inference profile, or ``fallback``.

        Best-effort by design: cost attribution must never be able to stop a
        generation, so a missing profile, a denied ListInferenceProfiles or any
        unexpected error keeps the id the caller would have used anyway.
        """
        wanted = cls.application_profile_name(model_id)
        cached = cls._application_profile_cache.get((region_name, wanted))
        if cached is not None:
            return cached or fallback
        try:
            client = boto_session.client("bedrock", region_name=region_name)
            paginator = client.get_paginator("list_inference_profiles")
            for page in paginator.paginate(typeEquals="APPLICATION"):
                for summary in page.get("inferenceProfileSummaries", []):
                    if summary.get("inferenceProfileName") == wanted:
                        arn = summary["inferenceProfileArn"]
                        cls._application_profile_cache[(region_name, wanted)] = arn
                        logger.debug(
                            "Using application inference profile '%s' (%s)",
                            wanted,
                            arn,
                        )
                        return arn
        except Exception as e:
            # WARNING, not DEBUG: the run is at INFO, and untagged spend is only
            # otherwise found in the next month's cost report.
            logger.warning(
                "Could not look up application inference profile '%s': %s", wanted, e
            )
            return fallback
        # Cache the negative result too: without it every model build re-lists.
        cls._application_profile_cache[(region_name, wanted)] = ""
        logger.warning(
            "No application inference profile named '%s'; using '%s'. Bedrock spend "
            "will not be tagged — run scripts/put_inference_profiles.py to enable "
            "cost attribution.",
            wanted,
            fallback,
        )
        return fallback

    @classmethod
    def _get_available_profiles(
        cls, boto_session: boto3.Session, region_name: str
    ) -> frozenset[str]:
        cached = cls._profile_set_cache.get(region_name)
        if cached is not None:
            return cached
        bedrock_client = boto_session.client("bedrock", region_name=region_name)
        response = bedrock_client.list_inference_profiles(
            maxResults=1000, typeEquals="SYSTEM_DEFINED"
        )
        profiles = frozenset(
            profile["inferenceProfileId"]
            for profile in response.get("inferenceProfileSummaries", [])
        )
        cls._profile_set_cache[region_name] = profiles
        return profiles

    @staticmethod
    def _build_cross_region_model_id(
        model_id: LanguageModelId, region_name: str, is_global: bool = False
    ) -> str:
        if is_global:
            return f"global.{model_id.value}"
        prefix = "apac" if region_name.startswith("ap-") else region_name[:2]
        return f"{prefix}.{model_id.value}"


class BedrockLanguageModelFactory:
    """Builds the chat model a pipeline step calls, on the Converse API."""

    BOTO_READ_TIMEOUT: ClassVar[int] = 300
    MAX_POOL_CONNECTIONS: ClassVar[int] = 50
    # Every model allows at least this much; the calls are not streamed.
    MAX_OUTPUT_TOKENS: ClassVar[int] = 64000
    # For the budget-thinking models: at least 1,024 and less than max_tokens.
    THINKING_BUDGET_TOKENS: ClassVar[int] = 4096

    def __init__(self, boto_session: boto3.Session | None = None) -> None:
        self.boto_session = boto_session or boto3.Session()
        self.region_name = self.boto_session.region_name
        self._client = self.boto_session.client(
            "bedrock-runtime",
            region_name=self.region_name,
            config=BotoConfig(
                read_timeout=self.BOTO_READ_TIMEOUT,
                connect_timeout=60,
                # No botocore retries: ``application.llm_batching`` owns them. With both
                # layers retrying a read timeout, one hung call could cost 4 x 300 s
                # per attempt and outlast the Batch attempt.
                retries={"total_max_attempts": 1, "mode": "standard"},
                max_pool_connections=self.MAX_POOL_CONNECTIONS,
            ),
        )

    def get_model(
        self,
        model_id: LanguageModelId,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        enable_thinking: bool = False,
        effort: str | None = None,
        stage: str | None = None,
    ) -> ChatBedrockConverse:
        """A chat model for one step. ``stage`` names the step in the usage log: the bill
        only knows the model."""
        contract = MODEL_CONTRACTS[model_id]
        max_tokens = min(max_tokens or self.MAX_OUTPUT_TOKENS, self.MAX_OUTPUT_TOKENS)
        resolved = BedrockCrossRegionModelHelper.get_cross_region_model_id(
            self.boto_session, model_id, self.region_name or ""
        )
        config: dict[str, Any] = {
            "model_id": resolved,
            "region_name": self.region_name,
            "client": self._client,
            "max_tokens": max_tokens,
            "callbacks": [TokenUsageLogger(stage, resolved)] if stage else None,
        }
        if resolved.startswith("arn:"):
            # An application profile's ARN does not name the provider.
            config["provider"] = contract.provider
        profile = self.boto_session.profile_name
        if profile and profile != "default":
            config["credentials_profile_name"] = profile
        if contract.sampling:
            # Budget thinking requires temperature 1.
            config["temperature"] = 1.0 if enable_thinking else temperature
        if fields := self._thinking_fields(
            contract, enable_thinking, effort, max_tokens
        ):
            config["additional_model_request_fields"] = fields
        logger.debug("Created language model '%s' with %s", resolved, fields)
        return ChatBedrockConverse(**config)

    @classmethod
    def _thinking_fields(
        cls,
        contract: RequestContract,
        enable_thinking: bool,
        effort: str | None,
        max_tokens: int,
    ) -> dict[str, Any]:
        """The model-specific request fields for thinking and its depth."""
        # A thinking model that was told to stop has no depth left to steer, and Haiku
        # 5.5 rejects an effort next to "disabled".
        stopped = not enable_thinking and contract.off is not None
        steerable = enable_thinking or contract.thinks_unasked
        if contract.provider == "openai":
            effort = contract.off if stopped else effort
            return {"reasoning": {"effort": effort}} if effort else {}
        fields: dict[str, Any] = {}
        if stopped:
            return {"thinking": {"type": contract.off}}
        if enable_thinking and contract.thinking == "budget":
            budget = min(cls.THINKING_BUDGET_TOKENS, max_tokens - 1024)
            return {"thinking": {"type": "enabled", "budget_tokens": max(budget, 1024)}}
        if enable_thinking:
            fields["thinking"] = {"type": "adaptive"}
        if effort and steerable:
            fields["output_config"] = {"effort": effort}
        return fields
