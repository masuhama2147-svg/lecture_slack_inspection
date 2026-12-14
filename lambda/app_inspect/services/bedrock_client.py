"""Amazon Bedrock（Converse API）を、OpenAI の chat.completions.create と同じ形で呼ぶ。

ViolationDetector の 2 段の判定（経路 B）を、プロンプトを変えずに Bedrock のモデルで動かすための部品。
Nova には response_format が無いので、返してほしい JSON の形をツールの入力として定義し、そのツールを必ず呼ばせる。
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Optional

import boto3
from botocore.config import Config

MAX_TOKENS = 1000
# Nova のツールの定義は、最上位のキーがこの 3 つに限られる
# https://docs.aws.amazon.com/nova/latest/userguide/tool-use-definition.html
_TOP_LEVEL_KEYS = ("type", "properties", "required")
# 応答が返らない呼び出しは 10 秒で打ち切って再試行する。354 件×3 回の測定（Nova Lite）では、
# 1 投稿の判定が 10 秒を超えたのは 1062 回のうち 11 回。再試行が重なると 1 回の呼び出しで約 40 秒になり、
# 判定は 2 段あるので、最悪の場合は app_inspect の Lambda の制限（60 秒）を超える（今後の課題）
_CLIENT_CONFIG = Config(connect_timeout=3, read_timeout=10, retries={"max_attempts": 3, "mode": "standard"})


def bedrock_model_from_env() -> Optional[str]:
    """DETECTION_MODE が bedrock のときに使うモデル ID。それ以外の方式なら None。

    モデル ID が無いまま進むと、判定の失敗が「違反なし」になる（ISS-01）ので、ここでエラーにする。
    """
    if os.environ.get("DETECTION_MODE", "").strip().lower() != "bedrock":
        return None
    model = os.environ.get("BEDROCK_MODEL_ID", "").strip()
    if not model:
        raise RuntimeError("Missing env var: BEDROCK_MODEL_ID (DETECTION_MODE=bedrock)")
    return model


class BedrockChatClient:
    """ViolationDetector が使う chat.completions.create だけを持つ"""

    def __init__(self, runtime=None):
        self._runtime = runtime or boto3.client("bedrock-runtime", config=_CLIENT_CONFIG)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *, model: str, messages: list, response_format: dict):
        spec = response_format["json_schema"]
        name = spec["name"]
        schema = {k: v for k, v in spec["schema"].items() if k in _TOP_LEVEL_KEYS}

        resp = self._runtime.converse(
            modelId=model,
            messages=[{"role": m["role"], "content": [{"text": m["content"]}]} for m in messages],
            # ツールを使う呼び出しは temperature 0 が推奨。同じ投稿が同じ判定になるようにする意味もある
            inferenceConfig={"temperature": 0, "maxTokens": MAX_TOKENS},
            toolConfig={
                "tools": [{"toolSpec": {"name": name, "inputSchema": {"json": schema}}}],
                "toolChoice": {"tool": {"name": name}},
            },
        )

        blocks = resp["output"]["message"]["content"]
        tool_input = next((b["toolUse"]["input"] for b in blocks if "toolUse" in b), None)
        if tool_input is None:
            raise ValueError(f"モデルがツールを呼ばなかった（stopReason={resp.get('stopReason')}）")

        usage = resp.get("usage", {})
        message = SimpleNamespace(content=json.dumps(tool_input, ensure_ascii=False))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(
                prompt_tokens=usage.get("inputTokens", 0),
                completion_tokens=usage.get("outputTokens", 0),
            ),
        )
