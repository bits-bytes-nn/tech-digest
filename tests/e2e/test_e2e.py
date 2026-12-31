"""The scenarios against the working tree; CI also runs them inside the image."""

import pytest

from tests.e2e.scenarios import SCENARIOS


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.__name__)
def test_scenario(scenario):
    scenario()
