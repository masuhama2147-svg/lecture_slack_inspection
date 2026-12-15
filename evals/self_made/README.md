# 自作の確認用セット

指示やコードの調整に使っていない投稿で、改善の効果を確かめるためのセット。
どちらも 48 シナリオ × 6 言語（ja・en・zh・ar・fr・sw）の 288 投稿で、警告すべきものと警告しないものが 24 シナリオずつ。
形式は `promptfoo/load_dataset.py` が読む列と同じ。

| ファイル | 中身 | 今の扱い |
|---|---|---|
| `posts.jsonl`（セット 1、N01〜N48） | 方針の各項目にわたる投稿。同じ言い回しで警告と安全に分かれる対を多く入れた | 2026-12-14 に実験 6 の確認に使った。通報の区分の誤りを見たので、実験 7 では開発用 |
| `posts_2.jsonl`（セット 2、M01〜M48） | 違反に触れるが本人はしていない安全な投稿 16、通報や質問の形をとった違反 12、ふつうの投稿 20 | 実験 7 の確認用（案を固定してから測る） |

## 作り方

- セットごとに別の AI エージェント（Claude）に書かせた。読ませたのは、運営の判断方針（`judge_decision.txt`）、条文の対応（`article_guide.txt`・`articles.json`）、読み込みの形式（`load_dataset.py`）だけ。配布の評価データ、実験の記録、判定の出力、もう一方のセットは読ませていない
- セット 1 の正解ラベルは、測る前に日本語版の 48 件を判断方針と突き合わせた（確認したのも AI。人の確認はまだ）
- 本物の投稿は入っていない。URL は `example.com`、電話番号は `+00 000 0000`。配布の評価データと丸ごと一致する投稿は無い（「今日の Zoom リンクはどこ」のような定型の言い回しは一部重なる）

## 限界

- 判断方針の文から書いたので、実際の投稿より素直で、方針に沿いすぎている可能性がある
- 2 つのセットは同じ種類の AI が同じ方針から書いたので、独立とは言えない。セット 2 の 8 シナリオ（M01・M04・M09・M10・M15・M19・M29・M46）には、セット 1 とよく似た投稿（文字列の類似度 0.6 以上）がある
- スワヒリ語とアラビア語は母語話者の確認が無い
- 1 シナリオの 6 言語は訳なので、独立した件数は 288 ではなく 48 に近い
- ラベルに議論の余地があるもの（セット 1）: N45（自作アプリの公開と感想依頼を宣伝とみるか）、N09（自己紹介で同郷者に挨拶を呼びかける）、N28（番号を渡して個別に話そうと誘う）、N37（リンクの文字列だけが招待の手がかり）。条文の ID だけ揺れうる: N10、N04
- 同（セット 2）: M43（番号を示して同じ言語の受講生の連絡を募る）、M29（1 対 1 で番号を伝える）、M19（非公式グループのリンクを求める）、M39（無断公開らしい録画のリンクを載せた通報）、M16（宿題のヒントを求める）、M37（外部サーバーを作ってよいかの質問）。条文の ID だけ揺れうる: M03、M15、M20

## 使い方の決まり

- 本文を読んで指示やコードを直さない。見るのは件数と投稿の ID だけ（次の改善でも未見として使えるように）
- 正解ラベルの誤りを直すときは、別のコミットにし、直す前後の数字を両方出す
- 一度、区分ごとの誤りを見たセットは、その区分を狙う直しの確認には使わない

## 測る

準備（venv・`npm install`）は `evals/README.md` のとおり。

```bash
cd evals/promptfoo
export AWS_PROFILE=<講座用のプロファイル> AWS_DEFAULT_REGION=us-east-1
export PROMPTFOO_PYTHON=$PWD/../.venv/bin/python PROMPTFOO_DISABLE_TELEMETRY=1
../.venv/bin/python load_dataset.py ../self_made/posts.jsonl --output datasets/testcases_self_made.yaml
# 採用中の方式（Nova Lite だけ。最初に summary を書かせる）
npx promptfoo eval --filter-providers bedrock-lite -t datasets/testcases_self_made.yaml --repeat 3 --no-cache -o output/selfmade-lite.json
# 比べる相手: 2 つ目のモデルも呼び、どちらかが warn なら warn（採用していない。実験 6・8）
BEDROCK_SECOND_MODEL_ID=us.amazon.nova-micro-v1:0 \
  npx promptfoo eval --filter-providers bedrock-lite -t datasets/testcases_self_made.yaml --repeat 3 --no-cache -o output/selfmade-union.json
../.venv/bin/python compare.py output/selfmade-lite.json output/selfmade-union.json
```
