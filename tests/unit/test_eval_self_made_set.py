"""自作の確認用セット（evals/self_made/posts*.jsonl）が、評価に使えて、公開しても困らない形であることのテスト。"""
import json
import re
from collections import defaultdict
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SETS = [REPO / "evals" / "self_made" / name for name in ("posts.jsonl", "posts_2.jsonl")]
ARTICLES = REPO / "lambda" / "common" / "data" / "articles.json"
LANGS = {"ja", "en", "zh", "ar", "fr", "sw"}


@pytest.fixture(params=SETS, ids=lambda p: p.stem)
def rows(request):
    return [json.loads(line) for line in request.param.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_every_scenario_has_all_languages_and_one_label(rows):
    scenarios = defaultdict(list)
    for r in rows:
        scenarios[r["scenario_id"]].append(r)

    for sid, posts in scenarios.items():
        assert {p["language"] for p in posts} == LANGS and len(posts) == len(LANGS), sid
        assert len({(p["is_violation"], p["violating_article"]) for p in posts}) == 1, sid
    labels = [posts[0]["is_violation"] for posts in scenarios.values()]
    assert labels.count(True) == labels.count(False) == 24


def test_violations_name_a_known_article_and_safe_posts_name_none(rows):
    known = {a["id"] for a in json.loads(ARTICLES.read_text(encoding="utf-8"))["articles"]}
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        if r["is_violation"] is True:
            assert r["violating_article"] in known, r["id"]
        else:
            assert r["is_violation"] is False and not r["violating_article"], r["id"]


def test_posts_carry_no_usable_link_or_contact(rows):
    for r in rows:
        for url in re.findall(r"(?:https?://|www\.)\S+", r["text"]):
            assert url.startswith("https://example.com/"), r["id"]
        assert not re.search(r"discord\.gg|t\.me/|wa\.me/|chat\.whatsapp\.com", r["text"], re.I), r["id"]
        for number in re.findall(r"\+?\d[\d\- ]{7,}\d", r["text"]):
            assert number == "+00 000 0000", r["id"]
        assert not re.search(r"[\w.+-]+@[\w-]+\.\w+", r["text"]), r["id"]
