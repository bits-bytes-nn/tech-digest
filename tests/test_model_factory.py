"""Unit tests for the Bedrock model-info registry and cross-region helpers.

These avoid real boto3/Bedrock calls by testing the pure logic: the model-info
table, max-token validation, and cross-region id construction.
"""

from __future__ import annotations

import pytest

import app.adapters.bedrock as factory_mod
from app.adapters.bedrock import (
    _LANGUAGE_MODEL_INFO,
    BedrockCrossRegionModelHelper,
    BedrockLanguageModelFactory,
    LanguageModelInfo,
)
from app.domain.constants import LanguageModelId


class TestModelInfoRegistry:
    def test_every_model_id_has_info(self):
        """EVERY enum member must have a LanguageModelInfo.

        This used to exempt "legacy models intentionally without info", checking
        only the current defaults. That exemption hid two members (Claude 3 Sonnet
        and Claude 3 Opus) with no registry entry at all — naming either one in
        config raised "Unsupported model ID" from the Summarizer/Greeter
        constructor, at runtime, on a weekly unattended job. The enum is the set
        of choices a config may make, so anything listed in it has to be
        buildable; a retired model belongs deleted, not listed-but-broken.
        """
        missing = [m for m in LanguageModelId if m not in _LANGUAGE_MODEL_INFO]
        assert not missing, (
            f"Model ids with no LanguageModelInfo: {missing}. Either add a "
            f"registry entry or remove the enum member — config can select it."
        )

    def test_info_fields_sane(self):
        for model_id, info in _LANGUAGE_MODEL_INFO.items():
            assert info.context_window_size >= 100_000, model_id
            assert info.max_output_tokens > 0, model_id

    def test_claude_5_generation_declares_the_new_request_contract(self):
        """Claude 5 models removed the sampling parameters and the explicit
        thinking budget. Getting either flag wrong is a silent, total failure —
        every request is rejected, the run still exits 0, and no email goes out
        (this is exactly how the Sonnet 5 adoption broke). Pin the contract so a
        newly added Claude 5 model cannot be registered without it."""
        generation_5 = [
            m
            for m in _LANGUAGE_MODEL_INFO
            if m.value.startswith(
                (
                    "anthropic.claude-sonnet-5",
                    "anthropic.claude-opus-5",
                    "anthropic.claude-haiku-5",
                    "anthropic.claude-fable-5",
                )
            )
        ]
        assert generation_5, "no Claude 5 models registered"
        for model_id in generation_5:
            info = _LANGUAGE_MODEL_INFO[model_id]
            assert info.supports_sampling_params is False, model_id
            assert info.uses_adaptive_thinking is True, model_id
            assert info.supports_thinking is True, model_id

    def test_opus_5_is_selectable(self):
        """Opus 5 must be usable as a filtering/summarization/greeting model."""
        assert LanguageModelId.CLAUDE_V5_OPUS.value == "anthropic.claude-opus-5"
        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V5_OPUS]
        assert info.supports_prompt_caching is True
        assert info.context_window_size >= 200_000


class TestValidateMaxTokens:
    def test_caps_to_model_max(self):
        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V4_6_SONNET]
        capped = BedrockLanguageModelFactory._validate_max_tokens(10_000_000, info)
        assert capped == info.max_output_tokens

    def test_none_uses_model_default(self):
        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V4_6_SONNET]
        assert (
            BedrockLanguageModelFactory._validate_max_tokens(None, info)
            == info.max_output_tokens
        )


class TestThinkingBudgetClamp:
    """The thinking budget must stay below max_tokens, else Bedrock 400s."""

    def _factory(self):
        # Bypass __init__ (which builds a boto client) — _apply_model_features
        # only needs the class methods/constants.
        return BedrockLanguageModelFactory.__new__(BedrockLanguageModelFactory)

    def test_budget_clamped_below_max_tokens(self):
        factory = self._factory()
        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V4_6_SONNET]
        config: dict = {"model_kwargs": {}}
        factory._apply_model_features(
            config,
            info,
            use_converse=False,
            enable_thinking=True,
            thinking_budget_tokens=10_000,
            max_tokens=4096,
        )
        budget = config["model_kwargs"]["thinking"]["budget_tokens"]
        assert budget < 4096
        assert budget >= 1024

    def test_budget_preserved_when_under_max(self):
        factory = self._factory()
        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V4_6_SONNET]
        config: dict = {"additional_model_request_fields": {}}
        factory._apply_model_features(
            config,
            info,
            use_converse=True,
            enable_thinking=True,
            thinking_budget_tokens=8192,
            max_tokens=64000,
        )
        think = config["additional_model_request_fields"]["thinking"]
        assert think["budget_tokens"] == 8192

    def test_thinking_disabled_when_max_tokens_too_small(self):
        # max_tokens below the minimum budget can't host any valid budget, so
        # thinking must be skipped rather than sending an invalid request.
        factory = self._factory()
        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V4_6_SONNET]
        config: dict = {"model_kwargs": {}}
        factory._apply_model_features(
            config,
            info,
            use_converse=False,
            enable_thinking=True,
            thinking_budget_tokens=4096,
            max_tokens=512,  # < MIN_THINKING_BUDGET
        )
        assert "thinking" not in config["model_kwargs"]

    def test_no_thinking_block_when_unsupported(self):
        factory = self._factory()
        # A model without thinking support must not get a thinking block.
        info = LanguageModelInfo(context_window_size=200000, max_output_tokens=8192)
        config: dict = {"model_kwargs": {}}
        factory._apply_model_features(
            config, info, use_converse=False, enable_thinking=True
        )
        assert "thinking" not in config["model_kwargs"]


class TestAdaptiveThinking:
    """Newer models (Sonnet 5+) reject the legacy thinking form
    (thinking.type="enabled" + budget_tokens) and require adaptive thinking.
    This guards the second regression that blocked summarization after the
    Sonnet 5 switch: every summarize call 400'd with
    "thinking.type.enabled is not supported for this model."
    """

    def _factory(self):
        return BedrockLanguageModelFactory.__new__(BedrockLanguageModelFactory)

    def test_adaptive_model_uses_adaptive_type_cross_region(self):
        factory = self._factory()
        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V5_SONNET]
        assert info.uses_adaptive_thinking is True
        config: dict = {"additional_model_request_fields": {}}
        factory._apply_model_features(
            config,
            info,
            use_converse=True,
            enable_thinking=True,
            thinking_budget_tokens=8192,
            max_tokens=64000,
        )
        thinking = config["additional_model_request_fields"]["thinking"]
        assert thinking == {"type": "adaptive"}
        assert "budget_tokens" not in thinking

    def test_adaptive_model_applies_effort_when_given(self):
        factory = self._factory()
        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V5_SONNET]
        config: dict = {"additional_model_request_fields": {}}
        factory._apply_model_features(
            config,
            info,
            use_converse=True,
            enable_thinking=True,
            effort="high",
        )
        amrf = config["additional_model_request_fields"]
        assert amrf["thinking"] == {"type": "adaptive"}
        assert amrf["output_config"] == {"effort": "high"}

    def test_adaptive_model_omits_effort_by_default(self):
        factory = self._factory()
        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V5_SONNET]
        config: dict = {"model_kwargs": {}}
        factory._apply_model_features(
            config, info, use_converse=False, enable_thinking=True
        )
        assert config["model_kwargs"]["thinking"] == {"type": "adaptive"}
        assert "output_config" not in config["model_kwargs"]

    def _capture_warnings(self, caplog, factory, **kwargs):
        # The project 'app' logger has propagate=False, so caplog's root handler
        # never sees its records; attach caplog's handler to it directly.
        import logging

        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V5_SONNET]
        config: dict = {"additional_model_request_fields": {}}
        app_logger = logging.getLogger("app")
        app_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.WARNING, logger="app"):
                factory._apply_model_features(
                    config, info, use_converse=True, enable_thinking=True, **kwargs
                )
        finally:
            app_logger.removeHandler(caplog.handler)
        return caplog.records

    def test_non_default_budget_warns_on_adaptive_model(self, caplog):
        # A tuned thinking_budget_tokens is a no-op for adaptive models; the
        # operator must be warned rather than silently ignored.
        factory = self._factory()
        records = self._capture_warnings(caplog, factory, thinking_budget_tokens=20000)
        assert any("ignored for adaptive" in r.message for r in records)

    def test_default_budget_does_not_warn_on_adaptive_model(self, caplog):
        factory = self._factory()
        records = self._capture_warnings(
            caplog,
            factory,
            thinking_budget_tokens=(
                BedrockLanguageModelFactory.DEFAULT_THINKING_BUDGET_TOKENS
            ),
        )
        assert not any("ignored for adaptive" in r.message for r in records)

    def test_legacy_model_still_uses_budget_form(self):
        factory = self._factory()
        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V4_6_SONNET]
        assert info.uses_adaptive_thinking is False
        config: dict = {"additional_model_request_fields": {}}
        factory._apply_model_features(
            config,
            info,
            use_converse=True,
            enable_thinking=True,
            thinking_budget_tokens=8192,
            max_tokens=64000,
        )
        thinking = config["additional_model_request_fields"]["thinking"]
        assert thinking["type"] == "enabled"
        assert thinking["budget_tokens"] == 8192


class TestSamplingParamGating:
    """Newer models (Sonnet 5+) removed the sampling params and reject requests
    that include `temperature`/`top_k`. The factory must omit them for those
    models while still sending them for transitional models that accept them.
    This guards the regression that silently produced zero-post digests: every
    Bedrock call 400'd with "`temperature` is deprecated for this model."
    """

    def _factory(self):
        factory = BedrockLanguageModelFactory.__new__(BedrockLanguageModelFactory)
        factory.region_name = "us-west-2"
        factory._client = None

        class _Session:
            profile_name = "default"

        factory.boto_session = _Session()
        return factory

    def test_sonnet_5_omits_temperature_cross_region(self):
        factory = self._factory()
        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V5_SONNET]
        assert info.supports_sampling_params is False
        config = factory._build_model_config(
            info, "us.anthropic.claude-sonnet-5", True, temperature=0.0, max_tokens=4096
        )
        assert "temperature" not in config

    def test_sonnet_5_omits_sampling_params_local(self):
        factory = self._factory()
        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V5_SONNET]
        config = factory._build_model_config(
            info, "anthropic.claude-sonnet-5", False, temperature=0.0, max_tokens=4096
        )
        model_kwargs = config["model_kwargs"]
        assert "temperature" not in model_kwargs
        assert "top_k" not in model_kwargs

    def test_transitional_model_keeps_temperature(self):
        factory = self._factory()
        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V4_6_SONNET]
        assert info.supports_sampling_params is True
        config = factory._build_model_config(
            info,
            "us.anthropic.claude-sonnet-4-6",
            True,
            temperature=0.0,
            max_tokens=4096,
        )
        assert config["temperature"] == 0.0

    def test_opus_4_8_omits_temperature(self):
        factory = self._factory()
        info = _LANGUAGE_MODEL_INFO[LanguageModelId.CLAUDE_V4_8_OPUS]
        assert info.supports_sampling_params is False
        config = factory._build_model_config(
            info, "us.anthropic.claude-opus-4-8", True, temperature=0.0, max_tokens=4096
        )
        assert "temperature" not in config


class TestGetModelRouting:
    """End-to-end wiring of get_model() — the composition glue that decides
    ChatBedrock vs ChatBedrockConverse and where sampling/thinking params land.
    This is exactly where the Sonnet-5 400s lived; the other tests bypass it by
    calling the private helpers directly."""

    def _factory(self):
        factory = BedrockLanguageModelFactory.__new__(BedrockLanguageModelFactory)
        factory.region_name = "us-west-2"
        factory._client = None

        class _Session:
            profile_name = "default"

        factory.boto_session = _Session()
        return factory

    def _capture(self, monkeypatch):
        """Stub both model classes; return a dict capturing which was built and
        with what kwargs."""
        captured: dict = {}

        def make(name):
            def _ctor(**kwargs):
                captured["class"] = name
                captured["kwargs"] = kwargs
                return object()

            return _ctor

        monkeypatch.setattr(factory_mod, "ChatBedrock", make("ChatBedrock"))
        monkeypatch.setattr(
            factory_mod, "ChatBedrockConverse", make("ChatBedrockConverse")
        )
        return captured

    def test_sonnet5_thinking_local_uses_converse_and_adaptive_no_temp(
        self, monkeypatch
    ):
        factory = self._factory()
        # Resolve to the bare (non-cross-region) id so use_converse=False but
        # use_converse=True (Sonnet 5 supports thinking).
        monkeypatch.setattr(
            BedrockCrossRegionModelHelper,
            "get_cross_region_model_id",
            classmethod(lambda cls, s, m, r: m.value),
        )
        captured = self._capture(monkeypatch)
        factory.get_model(
            LanguageModelId.CLAUDE_V5_SONNET,
            enable_thinking=True,
            temperature=0.0,
            max_tokens=4096,
        )
        assert captured["class"] == "ChatBedrockConverse"
        kwargs = captured["kwargs"]
        assert "temperature" not in kwargs
        amrf = kwargs.get("additional_model_request_fields", {})
        assert amrf.get("thinking") == {"type": "adaptive"}

    def test_transitional_cross_region_keeps_temperature(self, monkeypatch):
        factory = self._factory()
        monkeypatch.setattr(
            BedrockCrossRegionModelHelper,
            "get_cross_region_model_id",
            classmethod(lambda cls, s, m, r: f"us.{m.value}"),
        )
        captured = self._capture(monkeypatch)
        factory.get_model(
            LanguageModelId.CLAUDE_V4_6_SONNET,
            temperature=0.0,
            max_tokens=4096,
        )
        assert captured["class"] == "ChatBedrockConverse"  # cross-region
        assert captured["kwargs"]["temperature"] == 0.0

    def test_local_non_thinking_uses_chatbedrock(self, monkeypatch):
        factory = self._factory()
        monkeypatch.setattr(
            BedrockCrossRegionModelHelper,
            "get_cross_region_model_id",
            classmethod(lambda cls, s, m, r: m.value),
        )
        captured = self._capture(monkeypatch)
        factory.get_model(
            LanguageModelId.CLAUDE_V4_5_HAIKU,
            temperature=0.0,
            max_tokens=4096,
        )
        assert captured["class"] == "ChatBedrock"
        # Sampling params live under model_kwargs on the non-converse path.
        assert captured["kwargs"]["model_kwargs"]["temperature"] == 0.0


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


NEW_GENERATION = [
    LanguageModelId.CLAUDE_V5_6_SONNET,
    LanguageModelId.CLAUDE_V5_6_OPUS,
    LanguageModelId.CLAUDE_V5_5_HAIKU,
    LanguageModelId.CLAUDE_V5_5_SONNET,
    LanguageModelId.CLAUDE_V5_5_OPUS,
    LanguageModelId.CLAUDE_V5_1_FABLE,
    LanguageModelId.CLAUDE_V5_2_FABLE,
]
# What turns thinking off, per model that thinks when the field is omitted.
# Measured against Bedrock (Converse, us-west-2) on 2026-10-10: Sonnet 5.5 400s on
# "disabled" and names "between_tools" in the error; Opus 5.5 400s on both;
# Fable 5.1's model card says thinking "cannot be disabled" (5.2 is assumed to
# match: the account's data-retention mode refuses every request to it).
# Sonnet 5.6 400s on both (2026-12-27); Opus 5.6 is refused like Fable, and its
# model card says thinking "cannot be disabled".
THINKING_OFF = {
    LanguageModelId.CLAUDE_V5_SONNET: {"type": "disabled"},
    LanguageModelId.CLAUDE_V5_OPUS: {"type": "disabled"},
    LanguageModelId.CLAUDE_V5_5_HAIKU: {"type": "disabled"},
    LanguageModelId.CLAUDE_V5_5_SONNET: {"type": "between_tools"},
    LanguageModelId.CLAUDE_V5_5_OPUS: None,
    LanguageModelId.CLAUDE_V5_6_SONNET: None,
    LanguageModelId.CLAUDE_V5_6_OPUS: None,
    LanguageModelId.CLAUDE_V5_1_FABLE: None,
    LanguageModelId.CLAUDE_V5_2_FABLE: None,
}
SAMPLING_KEYS = ("temperature", "top_k", "top_p")


def _offline_factory() -> BedrockLanguageModelFactory:
    factory = BedrockLanguageModelFactory.__new__(BedrockLanguageModelFactory)
    factory.region_name = "us-west-2"
    factory._client = None

    class _Session:
        profile_name = "default"

    factory.boto_session = _Session()
    return factory


def _stub_resolution(monkeypatch, prefix: str = "") -> None:
    monkeypatch.setattr(
        BedrockCrossRegionModelHelper,
        "get_cross_region_model_id",
        classmethod(lambda cls, s, m, r: f"{prefix}{m.value}"),
    )


def _capture_ctor(monkeypatch) -> dict:
    captured: dict = {}

    def make(name):
        def _ctor(**kwargs):
            captured["class"] = name
            captured["kwargs"] = kwargs
            return object()

        return _ctor

    monkeypatch.setattr(factory_mod, "ChatBedrock", make("ChatBedrock"))
    monkeypatch.setattr(factory_mod, "ChatBedrockConverse", make("ChatBedrockConverse"))
    return captured


def _request_fields(captured: dict) -> dict:
    """Model-specific fields, read from the key the captured backend sends.

    Converse takes them as ``additional_model_request_fields`` and InvokeModel as
    ``model_kwargs``; a field under the other backend's key is a malformed request.
    """
    converse = captured["class"] == "ChatBedrockConverse"
    key, wrong = (
        ("additional_model_request_fields", "model_kwargs")
        if converse
        else ("model_kwargs", "additional_model_request_fields")
    )
    kwargs = captured["kwargs"]
    assert wrong not in kwargs, (captured["class"], kwargs[wrong])
    return kwargs.get(key, {})


class TestClaude55AndFable51:
    """Opus 5.5, Sonnet 5.5, Haiku 5.5 and Fable 5.1 return a 400 for sampling
    params and for a thinking budget, and each has its own rule for turning
    thinking off. Every one of those is a silent, total failure on the weekly job,
    so the request shape is pinned per model."""

    @pytest.mark.parametrize(
        ("model_id", "value"),
        [
            (LanguageModelId.CLAUDE_V5_5_HAIKU, "anthropic.claude-haiku-5-5"),
            (LanguageModelId.CLAUDE_V5_5_SONNET, "anthropic.claude-sonnet-5-5"),
            (LanguageModelId.CLAUDE_V5_5_OPUS, "anthropic.claude-opus-5-5"),
            (LanguageModelId.CLAUDE_V5_6_SONNET, "anthropic.claude-sonnet-5-6"),
            (LanguageModelId.CLAUDE_V5_6_OPUS, "anthropic.claude-opus-5-6"),
            (LanguageModelId.CLAUDE_V5_1_FABLE, "anthropic.claude-fable-5-1"),
            (LanguageModelId.CLAUDE_V5_2_FABLE, "anthropic.claude-fable-5-2"),
        ],
    )
    def test_id_is_the_bedrock_base_id(self, model_id, value):
        # No date/version suffix: the base ids and their global./us. profiles are
        # listed exactly like this by ListFoundationModels/ListInferenceProfiles.
        assert model_id.value == value
        assert LanguageModelId(value) is model_id

    @pytest.mark.parametrize("model_id", NEW_GENERATION)
    @pytest.mark.parametrize("prefix", ["", "global."])
    @pytest.mark.parametrize("enable_thinking", [False, True])
    def test_no_sampling_params_sent(
        self, monkeypatch, model_id, prefix, enable_thinking
    ):
        _stub_resolution(monkeypatch, prefix)
        captured = _capture_ctor(monkeypatch)
        _offline_factory().get_model(
            model_id,
            temperature=0.4,
            max_tokens=4096,
            enable_thinking=enable_thinking,
        )
        kwargs = captured["kwargs"]
        for key in SAMPLING_KEYS:
            assert key not in kwargs, (model_id, key)
            assert key not in _request_fields(captured), (model_id, key)

    @pytest.mark.parametrize("model_id", NEW_GENERATION)
    @pytest.mark.parametrize("prefix", ["", "global."])
    @pytest.mark.parametrize("effort", [None, "max"])
    def test_thinking_on_is_adaptive_never_budget(
        self, monkeypatch, model_id, prefix, effort
    ):
        _stub_resolution(monkeypatch, prefix)
        captured = _capture_ctor(monkeypatch)
        _offline_factory().get_model(
            model_id,
            enable_thinking=True,
            thinking_budget_tokens=20000,
            effort=effort,
            max_tokens=64000,
        )
        fields = _request_fields(captured)
        assert fields["thinking"] == {"type": "adaptive"}
        if effort:
            assert fields["output_config"] == {"effort": effort}
        else:
            assert "output_config" not in fields


class TestThinkingOff:
    """enable_thinking=False on a model that thinks when the field is omitted.

    Leaving the field out used to be the only "off" this factory knew, which on
    the whole Claude 5 generation — the default Sonnet 5 included — meant thinking
    ran anyway. Each model now gets its own off switch, or effort where it has none.
    """

    @pytest.mark.parametrize("model_id", list(THINKING_OFF))
    @pytest.mark.parametrize("prefix", ["", "global."])
    @pytest.mark.parametrize("effort", [None, "max"])
    def test_sends_the_models_off_switch(self, monkeypatch, model_id, prefix, effort):
        _stub_resolution(monkeypatch, prefix)
        captured = _capture_ctor(monkeypatch)
        _offline_factory().get_model(
            model_id, enable_thinking=False, effort=effort, max_tokens=4096
        )
        fields = _request_fields(captured)
        off = THINKING_OFF[model_id]
        if off is not None:
            assert fields["thinking"] == off
            # No thinking left to steer, and Haiku 5.5 400s on "max" + "disabled".
            assert "output_config" not in fields
        else:
            # No off switch: effort is the only depth control, so it must arrive.
            assert "thinking" not in fields
            if effort:
                assert fields["output_config"] == {"effort": effort}
            else:
                assert "output_config" not in fields

    @pytest.mark.parametrize(
        "model_id",
        [
            LanguageModelId.CLAUDE_V4_5_HAIKU,
            LanguageModelId.CLAUDE_V4_6_SONNET,
            LanguageModelId.CLAUDE_V4_7_OPUS,
            LanguageModelId.CLAUDE_V4_8_OPUS,
        ],
    )
    def test_omission_is_still_off_on_claude_4(self, monkeypatch, model_id):
        # Measured: none of these think when the field is omitted, so the request
        # stays exactly as it was before the off switch existed.
        _stub_resolution(monkeypatch, "us.")
        captured = _capture_ctor(monkeypatch)
        _offline_factory().get_model(model_id, enable_thinking=False, effort="high")
        fields = _request_fields(captured)
        assert "thinking" not in fields
        assert "output_config" not in fields

    def test_off_switch_only_on_models_that_need_one(self):
        for model_id, info in _LANGUAGE_MODEL_INFO.items():
            if info.thinking_off_type is not None:
                assert info.thinks_when_omitted, model_id

    @pytest.mark.parametrize("model_id", list(THINKING_OFF))
    @pytest.mark.parametrize("enable_thinking", [False, True])
    def test_real_converse_request(self, monkeypatch, model_id, enable_thinking):
        # Through the installed langchain_aws rather than a stub: the thinking
        # field that reaches the wire, with no sampling params. Builds a real
        # ChatBedrockConverse but sends nothing.
        import boto3

        factory = _offline_factory()
        factory._client = boto3.client(
            "bedrock-runtime",
            region_name="us-west-2",
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
        )
        _stub_resolution(monkeypatch, "global.")
        llm = factory.get_model(
            model_id, max_tokens=4096, enable_thinking=enable_thinking, temperature=0.0
        )
        params = llm._converse_params()
        inference = params.get("inferenceConfig", {})
        assert "temperature" not in inference
        assert "topP" not in inference
        fields = params.get("additionalModelRequestFields") or {}
        assert "top_k" not in fields
        expected = {"type": "adaptive"} if enable_thinking else THINKING_OFF[model_id]
        assert fields.get("thinking") == expected


# Every OpenAI-dialect entry, so a newly registered GPT model is covered too.
GPT_6 = [m for m, i in _LANGUAGE_MODEL_INFO.items() if i.request_dialect == "openai"]
# Measured 2026-10-10 (Terra 2026-11-01): GPT-6 Sol, Luna and GPT-6.1 Terra accept
# reasoning.effort "none"; GPT-6.1 / 6.2 Sol and the Astra models reject it and
# always reason (6.2 measured 2026-12-17).
GPT_CAN_STOP_REASONING = {
    LanguageModelId.GPT_6_SOL,
    LanguageModelId.GPT_6_LUNA,
    LanguageModelId.GPT_6_1_TERRA,
}


class TestOpenAIDialect:
    """GPT models on Bedrock reject temperature, stopSequences, a Converse
    cachePoint and every Anthropic thinking field; depth is reasoning.effort."""

    @pytest.mark.parametrize("model_id", GPT_6)
    @pytest.mark.parametrize("prefix", ["", "global."])
    @pytest.mark.parametrize("enable_thinking", [False, True])
    def test_no_anthropic_or_sampling_fields(
        self, monkeypatch, model_id, prefix, enable_thinking
    ):
        _stub_resolution(monkeypatch, prefix)
        captured = _capture_ctor(monkeypatch)
        _offline_factory().get_model(
            model_id,
            temperature=0.0,
            enable_thinking=enable_thinking,
            thinking_budget_tokens=8192,
            effort="high",
        )
        kwargs = captured["kwargs"]
        # Converse even on a bare id: InvokeModel would need OpenAI's own body.
        assert captured["class"] == "ChatBedrockConverse"
        assert "stop_sequences" not in kwargs
        fields = _request_fields(captured)
        for key in (*SAMPLING_KEYS, "thinking", "output_config"):
            assert key not in kwargs and key not in fields, key

    @pytest.mark.parametrize("model_id", GPT_6)
    @pytest.mark.parametrize("effort", [None, "max"])
    def test_thinking_on_sends_the_configured_effort(
        self, monkeypatch, model_id, effort
    ):
        _stub_resolution(monkeypatch, "global.")
        captured = _capture_ctor(monkeypatch)
        _offline_factory().get_model(model_id, enable_thinking=True, effort=effort)
        fields = _request_fields(captured)
        if effort:
            assert fields["reasoning"] == {"effort": effort}
        else:
            assert "reasoning" not in fields  # the model default, "medium"

    @pytest.mark.parametrize("model_id", GPT_6)
    @pytest.mark.parametrize("effort", [None, "medium"])
    def test_thinking_off(self, monkeypatch, model_id, effort):
        _stub_resolution(monkeypatch, "global.")
        captured = _capture_ctor(monkeypatch)
        _offline_factory().get_model(model_id, enable_thinking=False, effort=effort)
        fields = _request_fields(captured)
        if model_id in GPT_CAN_STOP_REASONING:
            assert fields["reasoning"] == {"effort": "none"}
        elif effort:
            assert fields["reasoning"] == {"effort": effort}
        else:
            assert "reasoning" not in fields

    @pytest.mark.parametrize("model_id", GPT_6)
    def test_prompt_caching_is_off(self, model_id):
        # A Converse cachePoint is refused with AccessDenied on these models.
        assert _LANGUAGE_MODEL_INFO[model_id].supports_prompt_caching is False

    @pytest.mark.parametrize("model_id", GPT_6)
    def test_real_converse_request(self, monkeypatch, model_id):
        import boto3

        factory = _offline_factory()
        factory._client = boto3.client(
            "bedrock-runtime",
            region_name="us-west-2",
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
        )
        _stub_resolution(monkeypatch, "global.")
        llm = factory.get_model(model_id, enable_thinking=False, temperature=0.0)
        params = llm._converse_params()
        inference = params.get("inferenceConfig", {})
        assert "temperature" not in inference
        assert "stopSequences" not in inference
        fields = params.get("additionalModelRequestFields") or {}
        assert "thinking" not in fields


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
