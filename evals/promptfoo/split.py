#!/usr/bin/env python3
"""評価データを、直すときに使う分（dev）と、最後の確認にだけ使う分（holdout）にシナリオ単位で分ける。

同じ scenario_id の投稿（6 言語の訳）は、必ず同じ側に入れる。分け方は SEED と scenario_id のハッシュだけで
決まり、人が選ばない。id の頭文字（W・S・JH・X）と、警告すべきかどうかの組ごとに、ほぼ半分ずつにする。

使い方（evals/promptfoo/ で。先に load_dataset.py を流す）:
    python split.py datasets/testcases.yaml
    # → split.json（scenario_id の一覧）と datasets/testcases_dev.yaml・testcases_holdout.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SEED = "pjt04-2026-12-14"


def assign(cases: list[dict], seed: str = SEED) -> dict[str, str]:
    """{scenario_id: "dev" | "holdout"}"""
    strata: dict[tuple[str, bool], set[str]] = defaultdict(set)
    for case in cases:
        v = case["vars"]
        sid = v["scenario_id"]
        strata[(re.match(r"[A-Za-z]*", sid).group(0), bool(v["expected_is_violation"]))].add(sid)

    sides: dict[str, str] = {}
    turn = 0  # 組をまたいで交互に割り振るので、全体の差も 1 以内になる
    for key in sorted(strata):
        for sid in sorted(strata[key], key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest()):
            sides[sid] = ("dev", "holdout")[turn % 2]
            turn += 1
    return sides


def split_cases(cases: list[dict], seed: str = SEED) -> tuple[list[dict], list[dict]]:
    sides = assign(cases, seed)
    dev = [c for c in cases if sides[c["vars"]["scenario_id"]] == "dev"]
    holdout = [c for c in cases if sides[c["vars"]["scenario_id"]] == "holdout"]
    return dev, holdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("testcases", type=Path)
    a = ap.parse_args()
    cases = yaml.safe_load(a.testcases.read_text(encoding="utf-8"))
    sides = assign(cases)
    record = {"seed": SEED}
    for part, rows in zip(("dev", "holdout"), split_cases(cases)):
        out = a.testcases.with_name(f"testcases_{part}.yaml")
        out.write_text(yaml.safe_dump(rows, allow_unicode=True, sort_keys=False), encoding="utf-8")
        record[part] = sorted(sid for sid, side in sides.items() if side == part)
        n_warn = sum(bool(c["vars"]["expected_is_violation"]) for c in rows)
        print(f"{part}: シナリオ {len(record[part])}・投稿 {len(rows)}（警告すべき {n_warn}）→ {out}")
    (HERE / "split.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
