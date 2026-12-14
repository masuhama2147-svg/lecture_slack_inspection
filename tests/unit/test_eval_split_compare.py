"""評価データの分割（split.py）と、改善前後の比較（compare.py）のテスト。データは架空。"""
import random
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evals" / "promptfoo"))

import compare  # noqa: E402
import split  # noqa: E402

LANGS = ["ja", "en", "zh", "ar", "fr", "sw"]


def _cases():
    scenarios = [(f"W{i:02d}", True) for i in range(1, 6)] + [(f"S{i:02d}", False) for i in range(1, 6)]
    cases = [
        {"vars": {"id": f"{sid}-{lang}", "scenario_id": sid, "expected_is_violation": warn}}
        for sid, warn in scenarios for lang in LANGS
    ]
    return cases + [{"vars": {"id": "X01", "scenario_id": "X01", "expected_is_violation": True}}]


def test_all_languages_of_a_scenario_stay_on_the_same_side():
    dev, holdout = split.split_cases(_cases())

    dev_ids = {c["vars"]["scenario_id"] for c in dev}
    holdout_ids = {c["vars"]["scenario_id"] for c in holdout}
    assert not dev_ids & holdout_ids
    assert len(dev) + len(holdout) == len(_cases())


def test_the_split_does_not_depend_on_the_order_of_the_posts():
    shuffled = _cases()
    random.Random(1).shuffle(shuffled)

    assert split.assign(shuffled) == split.assign(_cases())


def test_each_kind_of_scenario_is_split_about_in_half():
    sides = split.assign(_cases())

    for kind in ("W", "S"):
        counts = Counter(side for sid, side in sides.items() if sid.startswith(kind))
        assert abs(counts["dev"] - counts["holdout"]) <= 1
    total = Counter(sides.values())
    assert abs(total["dev"] - total["holdout"]) <= 1


def _results(flags: dict, errors=()):
    """promptfoo の結果の形。flags は {id: (正解, 判定)}"""
    return [
        {"vars": {"id": pid, "scenario_id": pid.split("-")[0], "language": pid.split("-")[1],
                  "expected_is_violation": expected},
         "response": {"output": {"error": "x" if pid in errors else None,
                                 "is_violation": None if pid in errors else got}}}
        for pid, (expected, got) in flags.items()
    ]


# 基準: 見逃し 3 件（ja 1・en 2）、誤検知 1 件
BASE = {
    "W01-ja": (True, False), "W01-en": (True, False), "W02-ja": (True, True), "W02-en": (True, True),
    "W03-en": (True, False), "S01-ja": (False, True), "S01-en": (False, False),
}


def _report(changes: dict, errors=()):
    return compare.compare(_results(BASE), _results({**BASE, **changes}, errors))


def test_counts_the_posts_that_were_fixed_and_broken():
    report = _report({"W01-ja": (True, True), "S01-ja": (False, False), "S01-en": (False, True)})

    assert report["fixed_misses"] == ["W01-ja"]
    assert report["new_misses"] == []
    assert report["fixed_false_alarms"] == ["S01-ja"]
    assert report["new_false_alarms"] == ["S01-en"]
    assert (report["base"]["misses"], report["cand"]["misses"]) == (3, 2)


def test_fewer_misses_within_the_false_alarm_budget_is_adopted():
    ok, reasons = compare.adopt(_report({"W01-ja": (True, True)}), fp_budget_rate=0.5)

    assert ok, reasons


def test_more_misses_in_one_language_is_rejected_even_if_the_total_goes_down():
    report = _report({"W01-en": (True, True), "W03-en": (True, True), "W02-ja": (True, False)})
    assert report["cand"]["misses"] < report["base"]["misses"]

    ok, reasons = compare.adopt(report, fp_budget_rate=0.5)

    assert not ok
    assert any("ja" in r for r in reasons)


def test_no_improvement_is_rejected():
    assert not compare.adopt(_report({}), fp_budget_rate=0.5)[0]


def test_too_many_false_alarms_is_rejected():
    ok, reasons = compare.adopt(_report({"W01-ja": (True, True), "S01-en": (False, True)}), fp_budget_rate=0.1)

    assert not ok
    assert any("誤検知" in r for r in reasons)


def test_a_failed_judgment_is_rejected_and_not_counted_as_a_miss():
    report = _report({"W01-ja": (True, True)}, errors=("W02-ja",))

    assert report["cand"]["failures"] == 1
    assert "W02-ja" not in report["new_misses"]
    assert not compare.adopt(report, fp_budget_rate=0.5)[0]


def test_a_candidate_that_skipped_posts_is_an_error():
    with pytest.raises(ValueError, match="W01-ja"):
        compare.compare(_results(BASE), _results({k: v for k, v in BASE.items() if k != "W01-ja"}))


def test_exact_mcnemar_p_value():
    assert compare.mcnemar_p(fixed=6, broken=0) == pytest.approx(0.03125)
    assert compare.mcnemar_p(fixed=0, broken=0) == 1.0
    assert compare.mcnemar_p(fixed=3, broken=3) == 1.0
