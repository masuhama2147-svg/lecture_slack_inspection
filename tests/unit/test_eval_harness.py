"""評価の共通部分（evals/promptfoo/harness.py）が、Bedrock の方式の呼び出しと費用を記録することのテスト。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evals" / "promptfoo"))

import harness  # noqa: E402
from app_inspect.services.bedrock_client import BedrockChatClient  # noqa: E402
from test_bedrock_client import ByModelRuntime, FakeRuntime, _tool_response  # noqa: E402


@pytest.mark.parametrize("model, price_in, price_out", [
    ("us.amazon.nova-lite-v1:0", 0.06, 0.24),
    ("us.amazon.nova-micro-v1:0", 0.035, 0.14),
])
def test_bedrock_mode_records_tokens_and_cost(monkeypatch, model, price_in, price_out):
    runtime = FakeRuntime(
        _tool_response({"decision": "warn", "candidates": ["11-v"], "reason": "勧誘"}, 1000, 100),
        _tool_response({"article_id": "11-v", "reason": "宗教の勧誘"}, 500, 50),
    )
    monkeypatch.setattr(harness, "BedrockChatClient", lambda: BedrockChatClient(runtime))
    monkeypatch.setattr(harness, "install_patches", lambda *args: None)
    monkeypatch.setattr(harness, "_clients", {})

    result = harness.detect("週末に祈りの会を開きます", mode="bedrock", model=model)

    assert result["error"] is None
    assert result["method"] == "Bedrock"
    assert [(c["model"], c["in"], c["out"]) for c in result["calls"]] == [(model, 1000, 100), (model, 500, 50)]
    assert result["cost_usd"] == pytest.approx((1500 * price_in + 150 * price_out) / 1e6, abs=1e-7)


def test_bedrock_mode_records_the_calls_to_both_models(monkeypatch):
    lite, micro = "us.amazon.nova-lite-v1:0", "us.amazon.nova-micro-v1:0"
    monkeypatch.setenv("BEDROCK_SECOND_MODEL_ID", micro)
    runtime = ByModelRuntime({
        lite: [_tool_response({"decision": "warn", "candidates": ["11-v"], "reason": "勧誘"}, 1000, 100),
               _tool_response({"article_id": "11-v", "reason": "宗教の勧誘"}, 500, 50)],
        micro: [_tool_response({"decision": "safe", "candidates": [], "reason": "雑談"}, 800, 80)],
    })
    monkeypatch.setattr(harness, "BedrockChatClient", lambda: BedrockChatClient(runtime))
    monkeypatch.setattr(harness, "install_patches", lambda *args: None)
    monkeypatch.setattr(harness, "_clients", {})

    result = harness.detect("週末に祈りの会を開きます", mode="bedrock", model=lite)

    assert result["error"] is None
    assert sorted((c["model"], c["in"], c["out"]) for c in result["calls"]) == sorted(
        [(lite, 1000, 100), (micro, 800, 80), (lite, 500, 50)])
    assert result["cost_usd"] == pytest.approx((1500 * 0.06 + 150 * 0.24 + 800 * 0.035 + 80 * 0.14) / 1e6, abs=1e-7)
