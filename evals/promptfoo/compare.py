#!/usr/bin/env python3
"""基準と改善案の結果（promptfoo eval -o の JSON）を投稿ごとに対にして、直した件数と壊した件数を出す。

使い方（evals/promptfoo/ で）:
    python compare.py output/base.json output/candidate.json --split split.json --part dev

出力は件数と投稿の id だけ（本文は出さない）。改善案を採る条件（下の adopt）を満たさないと終了コードが 1。
繰り返して流した結果は、1 回でも間違えた投稿を間違いと数える。
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

MAIN_LANGS = ["ja", "en", "zh", "ar", "fr", "sw"]
# 誤検知の上限。OpenAI 版の 354 件で 48 件という値を、件数に比例させて使う
FP_BUDGET_RATE = 48 / 354


def _collect(items: list[dict], ids: set[str] | None) -> dict[str, dict]:
    posts: dict[str, dict] = {}
    for item in items:
        v = item["vars"]
        if ids is not None and v["scenario_id"] not in ids:
            continue
        out = (item.get("response") or {}).get("output")
        failed = not isinstance(out, dict) or bool(out.get("error"))
        expected = bool(v["expected_is_violation"])
        got = None if failed else bool(out.get("is_violation"))
        post = posts.setdefault(v["id"], {
            "scenario": v["scenario_id"], "failed": False, "miss": False, "false_alarm": False,
            "lang": v["language"] if v["language"] in MAIN_LANGS else "mixed",
        })
        post["failed"] |= failed
        post["miss"] |= got is False and expected
        post["false_alarm"] |= got is True and not expected
    return posts


def _totals(posts: dict[str, dict]) -> dict:
    return {
        "n": len(posts),
        "misses": sum(p["miss"] for p in posts.values()),
        "false_alarms": sum(p["false_alarm"] for p in posts.values()),
        "failures": sum(p["failed"] for p in posts.values()),
        "by_lang": {
            lang: {k: sum(p[k] for p in posts.values() if p["lang"] == lang) for k in ("miss", "false_alarm")}
            for lang in sorted({p["lang"] for p in posts.values()})
        },
    }


def mcnemar_p(fixed: int, broken: int) -> float:
    """直した件数と壊した件数に偏りが無いとしたときの、両側の正確な p 値"""
    n = fixed + broken
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(fixed, broken) + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(base_items: list[dict], cand_items: list[dict], scenario_ids: set[str] | None = None) -> dict:
    base, cand = _collect(base_items, scenario_ids), _collect(cand_items, scenario_ids)
    missing = sorted(set(base) - set(cand))
    if missing:
        raise ValueError(f"改善案の結果に無い投稿がある（{len(missing)} 件）: {missing[:5]}")
    cand = {pid: cand[pid] for pid in base}

    def moved(kind: str, was: bool) -> list[str]:
        # 判定に失敗した投稿は、直した・壊したのどちらにも数えない
        return sorted(pid for pid in base
                      if not cand[pid]["failed"] and base[pid][kind] is was and cand[pid][kind] is not was)

    report = {
        "base": _totals(base),
        "cand": _totals(cand),
        "fixed_misses": moved("miss", True),
        "new_misses": moved("miss", False),
        "fixed_false_alarms": moved("false_alarm", True),
        "new_false_alarms": moved("false_alarm", False),
    }
    fixed = report["fixed_misses"] + report["fixed_false_alarms"]
    broken = report["new_misses"] + report["new_false_alarms"]
    report["p_value"] = mcnemar_p(len(fixed), len(broken))
    # 同じシナリオの 6 言語は独立でないので、シナリオ単位でも数える
    net: dict[str, int] = {}
    for pid in fixed:
        net[base[pid]["scenario"]] = net.get(base[pid]["scenario"], 0) + 1
    for pid in broken:
        net[base[pid]["scenario"]] = net.get(base[pid]["scenario"], 0) - 1
    report["scenarios_better"] = sum(v > 0 for v in net.values())
    report["scenarios_worse"] = sum(v < 0 for v in net.values())
    report["p_value_scenarios"] = mcnemar_p(report["scenarios_better"], report["scenarios_worse"])
    return report


def adopt(report: dict, fp_budget_rate: float = FP_BUDGET_RATE) -> tuple[bool, list[str]]:
    """改善案を採る条件。見逃しを増やさないことを最優先にする（発注書の方針）"""
    base, cand = report["base"], report["cand"]
    reasons = []
    if cand["failures"]:
        reasons.append(f"判定の失敗が {cand['failures']} 件ある")
    for lang, counts in cand["by_lang"].items():
        before = base["by_lang"][lang]["miss"]
        if counts["miss"] > before:
            reasons.append(f"{lang} の見逃しが増えた（{before} → {counts['miss']}）")
    budget = fp_budget_rate * cand["n"]
    if cand["false_alarms"] > budget:
        reasons.append(f"誤検知 {cand['false_alarms']} 件が上限 {budget:.1f} 件を超える")
    better = cand["misses"] < base["misses"] or (
        cand["misses"] == base["misses"] and cand["false_alarms"] < base["false_alarms"])
    if not better:
        reasons.append("見逃しが減っておらず、見逃し同数で誤検知が減ってもいない")
    return not reasons, reasons


def to_markdown(report: dict) -> str:
    base, cand = report["base"], report["cand"]
    lines = [f"投稿 {base['n']} 件", "", "| | 基準 | 改善案 |", "|---|---|---|"]
    for label, key in (("見逃し", "misses"), ("誤検知", "false_alarms"), ("判定の失敗", "failures")):
        lines.append(f"| {label} | {base[key]} | {cand[key]} |")
    for lang in base["by_lang"]:
        b, c = base["by_lang"][lang], cand["by_lang"][lang]
        lines.append(f"| {lang} 見逃し/誤検知 | {b['miss']}/{b['false_alarm']} | {c['miss']}/{c['false_alarm']} |")
    lines.append("")
    for label, key in (("直した見逃し", "fixed_misses"), ("新しい見逃し", "new_misses"),
                       ("直した誤検知", "fixed_false_alarms"), ("新しい誤検知", "new_false_alarms")):
        lines.append(f"- {label}（{len(report[key])}）: {', '.join(report[key]) or 'なし'}")
    lines.append(f"- McNemar の正確検定（投稿単位）p = {report['p_value']:.3f}。"
                 f"シナリオ単位では良化 {report['scenarios_better']}・悪化 {report['scenarios_worse']}、"
                 f"p = {report['p_value_scenarios']:.3f}（同じシナリオの 6 言語は独立でない）")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--split", type=Path, help="split.py が書いた split.json")
    ap.add_argument("--part", choices=["dev", "holdout"])
    a = ap.parse_args()
    if bool(a.split) != bool(a.part):
        ap.error("--split と --part は一緒に指定する")
    ids = set(json.loads(a.split.read_text(encoding="utf-8"))[a.part]) if a.split else None
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))["results"]["results"]  # noqa: E731
    report = compare(load(a.base), load(a.candidate), ids)
    ok, reasons = adopt(report)
    print(to_markdown(report))
    print(f"\n判定: {'採る' if ok else '採らない（' + '、'.join(reasons) + '）'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
