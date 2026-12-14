# 自作の確認用セット

指示やコードの調整に使っていない投稿で、改善の効果を確かめるためのセット。
`posts.jsonl` は 48 シナリオ × 6 言語（ja・en・zh・ar・fr・sw）の 288 投稿で、警告すべきものと警告しないものが 24 シナリオずつ。
形式は `promptfoo/load_dataset.py` が読む列と同じ。

## 作り方

- 別の AI エージェント（Claude）に書かせた。渡したのは、運営の判断方針（`judge_decision.txt`）、条文の対応（`article_guide.txt`・`articles.json`）、読み込みの形式（`load_dataset.py`）だけ。配布の評価データ、実験の記録、判定の出力は読ませていない
- 同じ言い回しで警告と安全に分かれる対を多く入れた（例: 公式の Slack チャンネルのリンクを尋ねる／外部の Telegram グループのリンクを求める）
- 正解ラベルは、測る前に日本語版の 48 件を判断方針と突き合わせた（確認したのも AI。人の確認はまだ）
- 本物の投稿は入っていない。URL は `example.com`、電話番号は `+00 000 0000`。配布の評価データと丸ごと一致する投稿は無い（「今日の Zoom リンクはどこ」のような定型の言い回しは一部重なる）

## 限界

- 判断方針の文から書いたので、実際の投稿より素直で、方針に沿いすぎている可能性がある
- スワヒリ語とアラビア語は母語話者の確認が無い
- 1 シナリオの 6 言語は訳なので、独立した件数は 288 ではなく 48 に近い
- ラベルに議論の余地があるもの: N45（自作アプリの公開と感想依頼を宣伝とみるか）、N09（自己紹介で同郷者に挨拶を呼びかける）、N28（番号を渡して個別に話そうと誘う）、N37（リンクの文字列だけが招待の手がかり）。条文の ID だけ揺れうるもの: N10、N04

## 使い方の決まり

- 本文を読んで指示やコードを直さない。見るのは件数と投稿の ID だけ（次の改善でも未見として使えるように）
- 正解ラベルの誤りを直すときは、別のコミットにし、直す前後の数字を両方出す
- 2026-12-14 に 1 回測り、区分ごとの誤りの件数を見た（`docs/final_project/PJT04_experiments.md`）。通報・注意喚起、講師の居場所を探る、解答を求める、の区分を狙う直しの確認には、新しいセットが要る

## 測る

準備（venv・`npm install`）は `evals/README.md` のとおり。

```bash
cd evals/promptfoo
export AWS_PROFILE=<講座用のプロファイル> AWS_DEFAULT_REGION=us-east-1
export PROMPTFOO_PYTHON=$PWD/../.venv/bin/python PROMPTFOO_DISABLE_TELEMETRY=1
../.venv/bin/python load_dataset.py ../self_made/posts.jsonl --output datasets/testcases_self_made.yaml
# 基準（Nova Lite だけ）
npx promptfoo eval --filter-providers bedrock-lite -t datasets/testcases_self_made.yaml --repeat 3 --no-cache -o output/selfmade-lite.json
# 2 つのモデルのどちらかが warn なら warn
BEDROCK_SECOND_MODEL_ID=us.amazon.nova-micro-v1:0 \
  npx promptfoo eval --filter-providers bedrock-lite -t datasets/testcases_self_made.yaml --repeat 3 --no-cache -o output/selfmade-union.json
../.venv/bin/python compare.py output/selfmade-lite.json output/selfmade-union.json
```
