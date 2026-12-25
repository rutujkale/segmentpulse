import copy
import json

import pytest

from segmentpulse.summarize.client import Summariser
from segmentpulse.summarize.prompt import build_input, template, user_message
from segmentpulse.summarize.validate import validate

PROFILE = {
    "customers": 1240, "order_count": 2.4, "avg_order_value": 512.4, "discount_pct": 24.1,
    "cod_share": 0.58, "return_rate": 0.09, "avg_rating": 3.7, "tier1_share": 0.2,
}  # fmt: skip
CHANGES = [{"metric": "cod_share", "before": 0.41, "after": 0.58, "psi": 0.12}]


@pytest.fixture
def source():
    return build_input(
        "SEG-004", "Deal seekers", 73, PROFILE, CHANGES, "unexpected", ([], []), {"delivery": 3}
    )


def answer(**changes):
    return {
        "segment_id": "SEG-004", "name": "Tier 2 value seekers",
        "summary": "COD share rose from 41% to 58%. The segment has 1,240 customers.",
        "key_changes": [{"metric": "cod_share", "from": 0.41, "to": 0.58}],
        "suggested_action": "Check prepaid payment failures.", **changes,
    }  # fmt: skip


def test_correct_answer_passes(source):
    assert validate(answer(), source) == []


@pytest.mark.parametrize(
    "bad",
    [
        {"summary": "COD share rose from 41% to 63%."},
        {"summary": "COD share rose by 17 points."},
        {"key_changes": [{"metric": "cod_share", "from": 0.41, "to": 0.68}]},
        {"key_changes": [{"metric": "returns", "from": 0.41, "to": 0.58}]},
        {"segment_id": "SEG-001"},
        {"summary": ""},
        {"extra": 1},
        {"key_changes": [{"metric": "cod_share", "from": "0.41", "to": 0.58}]},
    ],
)
def test_wrong_answers_fail(source, bad):
    assert validate(answer(**bad), source)


def test_missing_field_and_wrong_type_fail(source):
    out = answer()
    del out["name"]
    assert validate(out, source)
    assert validate("text", source)


def test_template_always_passes_its_own_check(source):
    assert validate(template(source), source) == []
    quiet = build_input("SEG-004", "Deal seekers", 73, PROFILE, [], "stable", ([], []), {})
    assert validate(template(quiet), quiet) == []


def test_retry_then_success_then_cache(source, tmp_path):
    calls = []

    def ask(messages):
        calls.append(messages)
        good = answer()
        return json.dumps(good if len(calls) == 2 else answer(summary="Up to 99%."))

    s = Summariser("m", tmp_path, ask)
    assert s(source)["source"] == "llm" and len(calls) == 2
    assert "99" in calls[1][0]["content"]
    assert s(source)["source"] == "llm_cached" and len(calls) == 2


def test_two_failures_fall_back_to_template(source, tmp_path):
    def broken(messages):
        raise TimeoutError("no network")

    out = Summariser("m", tmp_path, broken)(source)
    assert out["source"] == "template_after_failure"
    assert out["summary"] == template(source)["summary"]
    assert list(tmp_path.iterdir()) == []


def test_no_customer_ids_or_review_text_in_the_prompt(source):
    assert set(copy.deepcopy(source)) == {
        "segment_id", "name", "week", "drift_label", "festivals_running", "festivals_ended_recently", "profile_last_8_weeks",
        "changes_vs_trailing_baseline", "complaint_themes",
    }  # fmt: skip
    assert "customer_id" not in user_message(source)
