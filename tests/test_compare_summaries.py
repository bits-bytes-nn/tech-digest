"""The deterministic half of the summary comparison: what counts as a finding, a
preference and a verdict. The judge's answers are untrusted input to it."""

import pytest

from scripts.compare_summaries import (
    agreed_preference,
    confirmed,
    parse_json,
    sign_test,
)


@pytest.mark.parametrize(
    ("wins_a", "wins_b", "text"),
    [
        (0, 0, "no difference"),
        (2, 7, "no difference"),  # p = 0.18: nine articles, seven wins prove nothing
        (1, 8, "B is better"),
        (8, 1, "B is worse"),
    ],
)
def test_the_verdict_needs_more_than_a_majority(wins_a, wins_b, text):
    assert sign_test(wins_a, wins_b).text == text


def test_a_preference_must_survive_swapping_the_order():
    assert agreed_preference(1, 2) == "a"
    assert agreed_preference(2, 1) == "b"
    assert agreed_preference(1, 1) is None  # always picks the first: a position bias
    assert agreed_preference(0, 2) is None


def test_only_findings_with_a_real_quote_count():
    findings = [
        {"summary_quote": "지연을 22% 줄였습니다."},
        {"summary_quote": "지연을  22%\n줄였습니다"},  # spacing and punctuation differ
        {"summary_quote": "지연을 90% 줄였습니다"},
        {"summary_quote": ""},
        "not a finding",
    ]
    text = "이 방식은 지연을 22% 줄였습니다. 비용은 같습니다."
    assert confirmed(findings, "summary_quote", text) == findings[:2]
    assert confirmed(None, "summary_quote", text) == []


def test_json_is_read_through_a_code_fence():
    assert parse_json('```json\n{"better": 1}\n```') == {"better": 1}
    with pytest.raises(ValueError):
        parse_json("I cannot compare these.")
