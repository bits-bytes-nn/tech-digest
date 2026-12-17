"""Which models ``scripts/put_inference_profiles.py`` creates profiles for."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.adapters.bedrock import _LANGUAGE_MODEL_INFO
from app.domain.constants import LanguageModelId

_SCRIPT = (
    Path(__file__).resolve().parent.parent / "scripts" / "put_inference_profiles.py"
)


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("put_inference_profiles", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config():
    return SimpleNamespace(
        summarization=SimpleNamespace(
            filtering_model_id=LanguageModelId.GPT_6_2_SOL,
            summarization_model_id=LanguageModelId.CLAUDE_V5_5_SONNET,
            greeting_model_id=LanguageModelId.CLAUDE_V5_5_HAIKU,
        )
    )


def test_by_default_only_the_configured_models(script, config):
    models = script._models_to_profile(config, all_models=False)
    assert set(models) == {
        LanguageModelId.GPT_6_2_SOL,
        LanguageModelId.CLAUDE_V5_5_SONNET,
        LanguageModelId.CLAUDE_V5_5_HAIKU,
    }


def test_all_models_covers_the_registry_and_keeps_the_settings(script, config):
    models = script._models_to_profile(config, all_models=True)
    assert set(models) == set(_LANGUAGE_MODEL_INFO)
    assert models[LanguageModelId.GPT_6_2_SOL] == "summarization.filtering_model_id"
    assert models[LanguageModelId.GPT_6_ASTRA] == "registry"
