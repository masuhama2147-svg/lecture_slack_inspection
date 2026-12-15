## 最終課題での取り組み

発注書 PJT04「Slack 投稿の違反判定の精度向上と多言語対応」への取り組みです。
判定を Amazon Bedrock（Nova Lite）でも動かせるようにし、配布の 354 件（6 言語の対訳と言語混在）で OpenAI 版と同じ指標で比べ、見逃しを減らす改善をしました。
一番避けたい失敗は、警告すべき投稿の**見逃し**です。次に誤検知、言語による差、費用を見ています。

### 実装したこと

- **Bedrock の判定**（`lambda/app_inspect/services/bedrock_client.py`）: Converse API を `chat.completions.create` と同じ形で呼ぶ部品。返す JSON の形はツールの定義として渡し、temperature は 0。環境変数 `DETECTION_MODE=bedrock` と `BEDROCK_MODEL_ID` で選び、`app_inspect` と `app_batch` が同じ入口を使う。OpenAI の経路は変えていない
- **判定の失敗を「違反なし」にしない**: 1 段目の `decision` が読めない応答は、例外にして判定の失敗として数える（黙って通さない）
- **最初に `summary` を書かせる**（`violation_detector.py`）: 1 段目のスキーマに、投稿者自身がしていることを 1 文で書く項目を先頭に足した。判定には使わない。Nova はスキーマのキーを指定した順ではなくキー名のハッシュの順に書くため、この項目が条文や理由より先に書かれる（4 通りのキーの名前で確かめた。記録は `docs/final_project/PJT04_experiments.md` の実験 7・8）
- **任意で 2 つ目のモデル**: `BEDROCK_SECOND_MODEL_ID` を指定すると同時に呼び、どちらかが warn なら warn にする。既定では使わない
- **インフラ**（`infra/stacks/infra_stack.py`）: CDK のパラメータ `DetectionMode`・`BedrockModelId`・`BedrockSecondModelId`、`bedrock:InvokeModel` の権限、`app_inspect` の Lambda の制限を 30 → 60 秒に。`cdk synth` までは確認した（実際のデプロイと Slack 上の動作確認はしていない）
- **評価の道具**（`evals/`）: promptfoo から Bedrock を流せるようにし、データを開発用と確認用に分ける `split.py`、改善前後を投稿ごとに比べる `compare.py`、自作の未見セット（`evals/self_made/`。架空の投稿 48 シナリオ × 6 言語を 2 セット）を足した
- **テスト**: `pytest tests/` が 216 件通る。変えた処理ごとにテストを足した（`tests/unit/test_bedrock_client.py`、`test_bedrock_wiring.py`、`test_eval_*.py`）

### 結果

**配布の 354 件**（警告すべき 153 件）。Nova は 3 回測り、判定の失敗は 0 件。採用版は 1 回。OpenAI 版は発注書の値で、こちらでは測り直していない。

| 方式 | 見逃し | 誤検知 | 再現率 | 適合率 | 1 投稿の費用(USD) |
|---|---|---|---|---|---|
| OpenAI 版（発注書の値） | 9 | 48 | 0.941 | 0.750 | 0.000475 |
| Nova Lite（プロンプトは OpenAI 版と同じ。基準） | 14 | 16 | 0.908 | 0.897 | 0.000249 |
| **採用版（Nova Lite + 最初に summary）** | **1** | **35** | **0.993** | **0.813** | **0.000266** |

言語別（見逃し / 誤検知。件数は各言語 58 件）:

| | ja | en | zh | ar | fr | sw |
|---|---|---|---|---|---|---|
| Nova Lite（基準） | 1 / 2 | 1 / 2 | 2 / 3 | 3 / 4 | 2 / 2 | 5 / 3 |
| 採用版 | 0 / 6 | 0 / 4 | 0 / 7 | 0 / 4 | 0 / 4 | 1 / 10 |

- 見逃しは OpenAI 版（9）より少なく、どの言語も基準より増えていない。誤検知は OpenAI 版（48）より少ないが、基準（16）より増えた。**誤検知を 16 以下にする目標は満たしていない**
- 判定時間は中央値 1.76 秒・最大 5.42 秒

**未見の自作セット**（`evals/self_made/posts_2.jsonl`。288 件、警告すべき 144 件。3 回、1 回でも間違えた投稿を間違いと数える）。354 件は方式を選ぶのにも使ったので、こちらが未見の確認です。

| | Nova Lite（基準） | 採用版 | 参考: 2 つのモデル |
|---|---|---|---|
| 見逃し | 13 | **4** | 11 |
| 誤検知（警告しない 144 件のうち） | 50 | 68 | 65 |
| 判定の失敗 | 0 | 0 | 0 |
| 1 投稿の費用(USD) | 0.000267 | 0.000283 | 0.000398 |

- 直った見逃し 9、新しい見逃し 0。一方で誤検知は 19 件増え、1 件減った。見逃しを減らす代わりに、誤検知が増える
- 違いが偶然でないとは言えない（投稿単位の McNemar 検定 p = 0.136、シナリオ単位 p = 0.581）
- このセットは、違反に触れるだけの安全な投稿（違反の報告・注意・ルールの質問）を多く入れてあり、どの方式も警告しない投稿の 35〜47% を警告した。本番の割合ではない

### 試したこと（採らなかった案を含む）

全部の記録は [`docs/final_project/PJT04_experiments.md`](docs/final_project/PJT04_experiments.md)、合格ラインと採る条件は [`docs/final_project/PJT04_plan.md`](docs/final_project/PJT04_plan.md)。予想は実行の前に書き、結果はあとから足しました。

| 実験 | 内容 | 結果 |
|---|---|---|
| 1〜5 | 指示の言い足し、違反と判定した投稿の「報告・注意か」の確認の追加 | 開発用 177 件では見逃し 10 → 4 だったが、確認用 177 件では 4 → 8 に悪化（開発用に合わせすぎ）。**コードを戻した** |
| 6 | Nova Lite と Micro の両方に尋ね、どちらかが warn なら warn | 354 件で見逃し 14 → 10・誤検知 16 → 32。自作セット 1 で見逃し 12 → 9。いったん採用し、実験 8 の方式に置き換えた |
| 7 | 通報・注意喚起の誤検知を、生成の順を変えて直す | 直らず（誤検知が増えた）。**採らない** |
| 8 | 最初に `summary` を書かせる（Nova Lite だけ） | 未見の自作セット 2 で見逃し 11 → 4（2 つのモデルとの比較）。事前に決めた条件（どの言語も見逃しが増えない）はアラビア語の 1 → 2 で外れたが、理由を記録して**採用** |

### 限界

- 354 件は方式を選ぶのに使ったので、採用版の 354 件の数字は甘い。未見の確認は自作セット 2 だけ。投稿は AI が書き、ラベルも AI が確かめた（人の確認はまだ）
- シナリオは 64（6 言語あるものは 58）と少ない。1 言語の警告すべき投稿は約 25 件で、1 件で再現率が約 4 ポイント動く。同じシナリオの 6 言語の訳は独立でないので、投稿単位の検定は強さを大きく見せる
- **違反の報告・注意・質問の投稿への誤警告は、見逃しを増やさずには直せていない**（実験 2・3 は誤検知を減らしたが見逃しが大きく増えた。実験 4 は小さな効果で確認用に当てはまらず、実験 7 は直らなかった）。警告は管理者の通知チャンネルで却下できる（`app_alert`）が、誤検知は基準より増えている
- 温度 0 でも Nova の判定は毎回同じとは限らない（354 件の再測定で 1 投稿が違った）
- Lambda の時間切れの危険が残る。再試行が重なると 1 回の呼び出しで約 40 秒になり、2 段の判定の最悪の場合は 60 秒を超える。時間切れの投稿は警告されずに消える（Slack の再送は読み捨てる）
- 使えるモデルは講座の Bedrock の Nova Lite・Micro のみ

### 動かし方

```bash
pip install -r requirements.txt && pytest tests/        # テスト（216 件）

# デプロイの設定（CDK のパラメータ）
#   DetectionMode=bedrock  BedrockModelId=us.amazon.nova-lite-v1:0
#   BedrockSecondModelId は空のまま（2 つ目のモデルを使うときだけ指定）

# 評価（手順と指標の定義は evals/README.md）
cd evals/promptfoo
export AWS_PROFILE=<講座用のプロファイル> AWS_DEFAULT_REGION=us-east-1
export PROMPTFOO_PYTHON=$PWD/../.venv/bin/python PROMPTFOO_DISABLE_TELEMETRY=1
npx promptfoo eval --filter-providers bedrock-lite --no-cache -o output/bedrock-lite.json
../.venv/bin/python summarize.py output/bedrock-lite.json
```

配布のデータセットと評価の結果（投稿の本文を含む）はリポジトリに置きません。自作のセットは AI が書いた架空の投稿で、実在の投稿・個人情報・本物の連絡先は含みません（`evals/self_made/README.md`）。

---

## ディレクトリ構成

```
lecture_slack_inspection/
├── .github/               # GitHub Actions ワークフロー
├── contracts/             # API仕様・スキーマ・テストデータ
│   ├── specs/             # Markdown仕様書
│   ├── schemas/           # JSONスキーマ
│   └── fixtures/          # テスト用JSONフィクスチャ
├── evals/                 # プロンプト評価（promptfoo）
│   └── promptfoo/         # 評価設定・テストケース
├── infra/                 # AWS CDK インフラ定義
│   ├── stacks/            # CDKスタック
│   └── tests/             # インフラテスト
├── lambda/                # Lambda アプリケーション
│   ├── app_alert/         # 警告通知（承認ボタン）
│   ├── app_batch/         # バッチ処理（定期スキャン）
│   ├── app_inspect/       # 投稿検査（Events API）
│   ├── app_oauth/         # OAuth認証
│   ├── app_remind/        # リマインダー通知
│   ├── common/            # 共通モジュール
│   └── Dockerfile         # Lambdaコンテナ定義
├── prompt_engineering/    # プロンプトエンジニアリング
├── tests/                 # テストコード
│   ├── conftest.py        # pytest設定
│   ├── unit/              # ユニットテスト
│   └── integration/       # 統合テスト
├── requirements.txt       # 共通依存
└── README.md              # 本ファイル
```

---

## Lambda アプリケーション一覧

| Lambda | 役割 | トリガー |
|--------|------|----------|
| `app_inspect` | 投稿検査・違反判定 | Slack Events API |
| `app_alert` | 警告通知（承認ボタン） | Slack Interactive |
| `app_remind` | リマインダー送信 | スケジュール |
| `app_batch` | 一括スキャン処理 | スケジュール |
| `app_oauth` | ワークスペース認証 | Slack OAuth |

---

## 詳細ディレクトリ

### `contracts/`
API仕様・スキーマ・テストデータを管理。

| ディレクトリ | 説明 |
|-------------|------|
| `specs/` | Markdown仕様書（Block Kit、Lambda入力） |
| `schemas/` | JSONスキーマ（データ検証） |
| `fixtures/` | テスト用JSONデータ |

### `evals/`
プロンプト評価・改善。

- `promptfoo/`: 評価設定とテストケース
- 評価対象: `lambda/app_inspect/services/data/prompts/`

### `infra/`
AWSインフラ（CDK）。

- `stacks/`: API Gateway、Lambda、IAM定義
- `tests/`: CDKユニットテスト

### `lambda/`
アプリケーションコード（Bot本体）。

#### `app_inspect/` - 投稿検査
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |
| `services/inspection_flow.py` | 検出フロー制御 |
| `services/violation_detector.py` | 違反検出 |
| `services/moderation.py` | モデレーション処理 |
| `services/violation_transition.py` | 状態遷移 |
| `components/slack_builder.py` | Slackメッセージ構築 |
| `components/slack_event_parser.py` | イベント解析 |

#### `app_alert/` - 警告通知
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |
| `services/actions.py` | ボタンアクション処理 |

#### `app_remind/` - リマインダー
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |
| `services/reminder.py` | リマインダーロジック |

#### `app_batch/` - バッチ処理
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |
| `services/scanner.py` | スキャンロジック |

#### `app_oauth/` - OAuth認証
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |

#### `common/` - 共通モジュール
| ファイル | 説明 |
|----------|------|
| `notion_client.py` | Notion APIクライアント |
| `slack_utils.py` | Slackユーティリティ |
| `template_manager.py` | テンプレート管理 |
| `secret_manager.py` | シークレット管理 |
| `observability.py` | ログ・メトリクス |
| `health.py` | ヘルスチェック |

### `tests/`
テストコード。

| ディレクトリ | 説明 |
|-------------|------|
| `conftest.py` | pytest設定・フィクスチャー |
| `unit/` | ユニットテスト |
| `integration/` | 連携テスト・契約検証 |

---

### プロンプト更新
- 本番: `lambda/app_inspect/services/data/prompts/`
- 評価: `evals/promptfoo/`

### テスト追加
- ユニット: `tests/unit/test_<app>.py`
- 統合: `tests/integration/`
- 契約: `tests/integration/test_a_to_b_flow_contract.py`

### ログ確認
- `lambda/common/observability.py`で構造化ログ
- CloudWatch Logsで参照