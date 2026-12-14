"""BedrockChatClient（Converse API を chat.completions.create の形で呼ぶ部品）と、Bedrock の判定方式のテスト。"""
import json

import pytest

from app_inspect.services.bedrock_client import BedrockChatClient
from app_inspect.services.violation_detector import ViolationDetector

MODEL = "us.amazon.nova-lite-v1:0"

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "warn_decision_cands",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"decision": {"type": "string", "enum": ["warn", "safe"]}},
            "required": ["decision"],
            "additionalProperties": False,
        },
    },
}


class FakeRuntime:
    """boto3 の bedrock-runtime の代わり。用意した応答を順に返し、受けた引数を残す"""

    def __init__(self, *responses):
        self._responses = list(responses)
        self.requests = []

    def converse(self, **kwargs):
        self.requests.append(kwargs)
        return self._responses.pop(0)


def _tool_response(payload, in_tokens=120, out_tokens=30):
    return {
        "output": {"message": {"role": "assistant", "content": [
            {"toolUse": {"toolUseId": "t1", "name": "tool", "input": payload}},
        ]}},
        "stopReason": "tool_use",
        "usage": {"inputTokens": in_tokens, "outputTokens": out_tokens},
    }


def _create(runtime):
    return BedrockChatClient(runtime).chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "hello"}],
        response_format=RESPONSE_FORMAT,
    )


def test_returns_tool_input_as_json_content_with_token_usage():
    resp = _create(FakeRuntime(_tool_response({"decision": "warn"})))

    assert json.loads(resp.choices[0].message.content) == {"decision": "warn"}
    assert resp.usage.prompt_tokens == 120
    assert resp.usage.completion_tokens == 30


def test_forces_the_schema_as_a_tool_with_only_the_keys_nova_accepts():
    runtime = FakeRuntime(_tool_response({"decision": "safe"}))

    _create(runtime)

    sent = runtime.requests[0]
    assert sent["modelId"] == MODEL
    assert sent["messages"] == [{"role": "user", "content": [{"text": "hello"}]}]
    assert sent["toolConfig"]["toolChoice"] == {"tool": {"name": "warn_decision_cands"}}
    schema = sent["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
    assert set(schema) == {"type", "properties", "required"}
    assert schema["properties"]["decision"]["enum"] == ["warn", "safe"]
    assert sent["inferenceConfig"]["temperature"] == 0


def test_raises_when_the_model_does_not_call_the_tool():
    runtime = FakeRuntime({
        "output": {"message": {"role": "assistant", "content": [{"text": "safe"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1},
    })

    with pytest.raises(ValueError, match="end_turn"):
        _create(runtime)


def test_bedrock_mode_judges_by_chat_calls_without_the_decisions_api(mocker):
    post = mocker.patch("app_inspect.services.violation_detector.requests.post")
    runtime = FakeRuntime(
        _tool_response({"decision": "warn", "candidates": ["11-v", "11-xiii"], "reason": "勧誘"}),
        _tool_response({"stance": "act", "reason": "参加を呼びかけている"}),
        _tool_response({"article_id": "11-v", "reason": "宗教の勧誘にあたる"}),
    )
    detector = ViolationDetector(
        openai_client=BedrockChatClient(runtime), judge_model=MODEL, detection_mode="bedrock",
    )

    result = detector.detect("週末に祈りの会を開きます")

    post.assert_not_called()
    assert [r["modelId"] for r in runtime.requests] == [MODEL, MODEL, MODEL]
    assert result.is_violation is True
    assert result.article_id == "11-v"
    assert result.method == "Bedrock"
    assert "[luna]" not in result.reason


@pytest.mark.parametrize("payload", [{}, {"decision": "violation", "candidates": [], "reason": "x"}])
def test_an_answer_without_a_valid_decision_is_a_failure_not_a_clean_post(payload):
    detector = ViolationDetector(
        openai_client=BedrockChatClient(FakeRuntime(_tool_response(payload))),
        judge_model=MODEL, detection_mode="bedrock",
    )

    result = detector.detect("週末に祈りの会を開きます")

    assert result.reason.startswith("LLM判定エラー")


@pytest.mark.parametrize("mode, used, unused", [
    ("bedrock", "judge_decision_bedrock.txt", "judge_decision.txt"),
    ("luna", "judge_decision.txt", "judge_decision_bedrock.txt"),
])
def test_each_route_reads_its_own_first_stage_prompt(mocker, mode, used, unused):
    from app_inspect.services import violation_detector as vd
    spy = mocker.spy(vd, "_load_prompt")
    runtime = FakeRuntime(_tool_response({"decision": "safe", "candidates": [], "reason": "雑談"}))

    ViolationDetector(
        openai_client=BedrockChatClient(runtime), judge_model=MODEL, detection_mode=mode,
    ).detect("こんにちは")

    loaded = [c.args[0] for c in spy.call_args_list]
    assert used in loaded
    assert unused not in loaded
    # ファイルが読めないと空のプロンプトになり、投稿が送られない
    assert "こんにちは" in runtime.requests[0]["messages"][0]["content"][0]["text"]


WARN = {"decision": "warn", "candidates": ["11-v"], "reason": "勧誘"}
PICKED = {"article_id": "11-v", "reason": "宗教の勧誘にあたる"}


def _detect(runtime, text, mode="bedrock"):
    return ViolationDetector(
        openai_client=BedrockChatClient(runtime), judge_model=MODEL, detection_mode=mode,
    ).detect(text)


@pytest.mark.parametrize("stance", ["report", "remind"])
def test_a_post_that_only_talks_about_a_violation_is_not_flagged(stance):
    runtime = FakeRuntime(_tool_response(WARN), _tool_response({"stance": stance, "reason": "相談"}))

    result = _detect(runtime, "祈りの会に誘われたので相談です")

    assert result.is_violation is False
    assert result.article_id is None
    assert len(runtime.requests) == 2  # 条文は選ばない
    assert "祈りの会に誘われたので相談です" in runtime.requests[1]["messages"][0]["content"][0]["text"]


@pytest.mark.parametrize("verdict", [
    {"stance": "act", "reason": "x"}, {"stance": "ask_rule", "reason": "x"}, {}, {"stance": "other"}])
def test_the_warning_stands_unless_the_check_says_it_is_only_talk(verdict):
    runtime = FakeRuntime(_tool_response(WARN), _tool_response(verdict), _tool_response(PICKED))

    result = _detect(runtime, "祈りの会に来てください")

    assert result.is_violation is True
    assert result.article_id == "11-v"


def test_the_warning_stands_when_the_check_fails():
    no_tool = {"output": {"message": {"content": [{"text": "act"}]}}, "stopReason": "end_turn"}
    runtime = FakeRuntime(_tool_response(WARN), no_tool, _tool_response(PICKED))

    result = _detect(runtime, "祈りの会に来てください")

    assert result.is_violation is True


def test_the_openai_fallback_route_has_no_extra_check():
    runtime = FakeRuntime(_tool_response(WARN), _tool_response(PICKED))

    assert _detect(runtime, "祈りの会に来てください", mode="luna").is_violation is True
    assert len(runtime.requests) == 2
