"""What each model is sent. The requests are built by the installed langchain_aws, so a
field that a model rejects, or one that the library drops, shows here."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import boto3
import pytest
import yaml

from app import configs
from app.adapters.bedrock import (
    CLAUDE_5,
    CLAUDE_5_5_SONNET,
    CLAUDE_ADAPTIVE,
    CLAUDE_ALWAYS_THINKS,
    CLAUDE_BUDGET,
    GPT,
    GPT_CAN_STOP,
    MODEL_CONTRACTS,
    BedrockCrossRegionModelHelper,
    BedrockLanguageModelFactory,
)
from app.domain.constants import LanguageModelId


def test_every_selectable_model_has_a_contract():
    """A stage config may name any id of the enum; one without a contract would fail
    only when the Saturday run builds the model."""
    assert set(MODEL_CONTRACTS) == set(LanguageModelId)


@pytest.fixture
def request_for(monkeypatch):
    """The Converse request a ``get_model`` call leads to."""
    monkeypatch.setattr(
        BedrockCrossRegionModelHelper,
        "get_cross_region_model_id",
        classmethod(lambda cls, _session, model_id, _region: f"us.{model_id.value}"),
    )
    session = boto3.Session(
        aws_access_key_id="test", aws_secret_access_key="test", region_name="us-west-2"
    )
    factory = BedrockLanguageModelFactory(boto_session=session)

    def build(model_id: LanguageModelId, **options: Any) -> dict[str, Any]:
        return factory.get_model(model_id, **options)._converse_params()

    return build


ADAPTIVE = {"thinking": {"type": "adaptive"}}
LOW = {"output_config": {"effort": "low"}}


@pytest.mark.parametrize(
    ("contract", "asked", "effort", "fields"),
    [
        (CLAUDE_BUDGET, False, "low", None),
        (CLAUDE_BUDGET, True, "low", {"type": "enabled", "budget_tokens": 4096}),
        (CLAUDE_ADAPTIVE, False, "low", None),
        (CLAUDE_ADAPTIVE, True, "low", ADAPTIVE | LOW),
        # The off switch goes alone: Haiku 5.5 rejects an effort beside it.
        (CLAUDE_5, False, "low", {"type": "disabled"}),
        (CLAUDE_5, True, None, ADAPTIVE),
        (CLAUDE_5_5_SONNET, False, "low", {"type": "between_tools"}),
        # No off switch: effort is the only control, asked to think or not.
        (CLAUDE_ALWAYS_THINKS, False, None, None),
        (CLAUDE_ALWAYS_THINKS, False, "low", LOW),
        (CLAUDE_ALWAYS_THINKS, True, "low", ADAPTIVE | LOW),
        (GPT, False, None, None),
        (GPT, False, "low", {"reasoning": {"effort": "low"}}),
        (GPT_CAN_STOP, False, "low", {"reasoning": {"effort": "none"}}),
        (GPT_CAN_STOP, True, "low", {"reasoning": {"effort": "low"}}),
    ],
)
def test_thinking_follows_the_contract(request_for, contract, asked, effort, fields):
    if fields and "type" in fields:
        fields = {"thinking": fields}
    for model_id in (m for m, c in MODEL_CONTRACTS.items() if c is contract):
        request = request_for(model_id, enable_thinking=asked, effort=effort)
        assert request.get("additionalModelRequestFields") == fields, model_id


@pytest.mark.parametrize(
    ("role", "model_id", "fields"),
    [
        # Each rejects the off switch the others need, and then every call fails.
        ("filtering", LanguageModelId.GPT_6_2_SOL, None),
        ("summarization", LanguageModelId.CLAUDE_V5_6_SONNET, None),
        (
            "greeting",
            LanguageModelId.CLAUDE_V5_5_HAIKU,
            {"thinking": {"type": "disabled"}},
        ),
    ],
)
def test_the_models_in_use_get_the_request_they_accept(
    request_for, role, model_id, fields
):
    """Spelled out, not read from ``MODEL_CONTRACTS``: a wrong line there must fail."""
    template = Path(configs.__file__).with_name("config-template.yaml")
    summarization = yaml.safe_load(template.read_text("utf-8"))["summarization"]
    assert summarization[f"{role}_model_id"] == model_id.value, "update this table too"
    request = request_for(model_id, temperature=0.0, enable_thinking=False)
    assert request.get("additionalModelRequestFields") == fields
    assert "temperature" not in request["inferenceConfig"]


@pytest.mark.parametrize("model_id", list(LanguageModelId))
def test_only_models_that_sample_are_sent_a_temperature(request_for, model_id):
    sent = request_for(model_id, temperature=0.4)["inferenceConfig"]
    assert ("temperature" in sent) == (MODEL_CONTRACTS[model_id] is CLAUDE_BUDGET)
    assert "stopSequences" not in sent  # GPT models reject the field


def test_budget_thinking_needs_temperature_one_and_room_below_the_cap(request_for):
    haiku = LanguageModelId.CLAUDE_V4_5_HAIKU
    request = request_for(haiku, enable_thinking=True, max_tokens=4096, temperature=0.0)
    assert request["inferenceConfig"] == {"maxTokens": 4096, "temperature": 1.0}
    thinking = request["additionalModelRequestFields"]["thinking"]
    assert 1024 <= thinking["budget_tokens"] < 4096


@pytest.mark.parametrize(
    ("asked", "sent"), [(None, 64000), (4096, 4096), (10**6, 64000)]
)
def test_the_output_cap(request_for, asked, sent):
    request = request_for(LanguageModelId.CLAUDE_V5_6_SONNET, max_tokens=asked)
    assert request["inferenceConfig"]["maxTokens"] == sent


class TestCrossRegionIdConstruction:
    def test_global_prefix(self):
        out = BedrockCrossRegionModelHelper._build_cross_region_model_id(
            LanguageModelId.CLAUDE_V4_6_SONNET, "us-west-2", is_global=True
        )
        assert out == "global.anthropic.claude-sonnet-4-6"

    def test_us_regional_prefix(self):
        out = BedrockCrossRegionModelHelper._build_cross_region_model_id(
            LanguageModelId.CLAUDE_V4_6_SONNET, "us-west-2", is_global=False
        )
        assert out == "us.anthropic.claude-sonnet-4-6"

    def test_apac_regional_prefix(self):
        out = BedrockCrossRegionModelHelper._build_cross_region_model_id(
            LanguageModelId.CLAUDE_V4_6_SONNET, "ap-northeast-2", is_global=False
        )
        assert out == "apac.anthropic.claude-sonnet-4-6"


class _FakeBedrock:
    def __init__(self, profile_ids: list[str]):
        self._profile_ids = profile_ids
        self.calls = 0

    def list_inference_profiles(self, **kwargs):
        self.calls += 1
        return {
            "inferenceProfileSummaries": [
                {"inferenceProfileId": pid} for pid in self._profile_ids
            ]
        }


class _FakeSession:
    def __init__(self, bedrock):
        self._bedrock = bedrock

    def client(self, service, region_name=None):
        assert service == "bedrock"
        return self._bedrock


class TestCrossRegionResolution:
    """The availability-driven selection + memoization + error fallback in
    get_cross_region_model_id (previously untested — only the pure id builder
    was covered)."""

    def setup_method(self):
        # The profile-set cache is class-level; clear it between tests.
        BedrockCrossRegionModelHelper._profile_set_cache.clear()

    def teardown_method(self):
        BedrockCrossRegionModelHelper._profile_set_cache.clear()

    def test_regional_profile_chosen_when_available(self):
        bedrock = _FakeBedrock(["apac.anthropic.claude-sonnet-5"])
        session = _FakeSession(bedrock)
        out = BedrockCrossRegionModelHelper.get_cross_region_model_id(
            session, LanguageModelId.CLAUDE_V5_SONNET, "ap-northeast-2"
        )
        assert out == "apac.anthropic.claude-sonnet-5"

    def test_global_profile_preferred(self):
        bedrock = _FakeBedrock(
            ["global.anthropic.claude-sonnet-5", "apac.anthropic.claude-sonnet-5"]
        )
        session = _FakeSession(bedrock)
        out = BedrockCrossRegionModelHelper.get_cross_region_model_id(
            session, LanguageModelId.CLAUDE_V5_SONNET, "ap-northeast-2"
        )
        assert out == "global.anthropic.claude-sonnet-5"

    def test_falls_back_to_bare_id_when_no_profile(self):
        bedrock = _FakeBedrock(["us.some.other.model"])
        session = _FakeSession(bedrock)
        out = BedrockCrossRegionModelHelper.get_cross_region_model_id(
            session, LanguageModelId.CLAUDE_V5_SONNET, "us-west-2"
        )
        assert out == "anthropic.claude-sonnet-5"

    def test_falls_back_and_does_not_raise_on_list_error(self):
        class _BoomBedrock:
            def list_inference_profiles(self, **kwargs):
                raise RuntimeError("AccessDenied: ListInferenceProfiles")

        session = _FakeSession(_BoomBedrock())
        out = BedrockCrossRegionModelHelper.get_cross_region_model_id(
            session, LanguageModelId.CLAUDE_V5_SONNET, "us-west-2"
        )
        assert out == "anthropic.claude-sonnet-5"

    def test_profile_list_memoized_per_region(self):
        bedrock = _FakeBedrock(["apac.anthropic.claude-sonnet-5"])
        session = _FakeSession(bedrock)
        for _ in range(4):
            BedrockCrossRegionModelHelper.get_cross_region_model_id(
                session, LanguageModelId.CLAUDE_V5_SONNET, "ap-northeast-2"
            )
        # Resolved 4 times but the profile catalog is listed only ONCE.
        assert bedrock.calls == 1

    def test_transient_error_not_cached(self):
        # A failed listing must not be pinned: a later successful call resolves.
        class _FlakyBedrock:
            def __init__(self):
                self.calls = 0

            def list_inference_profiles(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("throttled")
                return {
                    "inferenceProfileSummaries": [
                        {"inferenceProfileId": "us.anthropic.claude-sonnet-5"}
                    ]
                }

        bedrock = _FlakyBedrock()
        session = _FakeSession(bedrock)
        first = BedrockCrossRegionModelHelper.get_cross_region_model_id(
            session, LanguageModelId.CLAUDE_V5_SONNET, "us-west-2"
        )
        assert first == "anthropic.claude-sonnet-5"  # fell back
        second = BedrockCrossRegionModelHelper.get_cross_region_model_id(
            session, LanguageModelId.CLAUDE_V5_SONNET, "us-west-2"
        )
        assert second == "us.anthropic.claude-sonnet-5"  # retried and resolved


def test_botocore_does_not_retry_so_tenacity_is_the_only_layer():
    # Both layers retrying one read timeout let a hung call cost 4 x 300 s per
    # tenacity attempt, longer than the Batch attempt limit.
    import boto3

    factory = BedrockLanguageModelFactory(
        boto3.Session(
            region_name="us-west-2",
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
        )
    )
    assert factory._client.meta.config.retries["total_max_attempts"] == 1
