"""BedrockChatClient（Converse API を chat.completions.create の形で呼ぶ部品）と、Bedrock の判定方式のテスト。"""
import json
import threading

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


class ByModelRuntime:
    """呼び出しの順ではなく、モデルごとに用意した応答を返す（2 つのモデルは並列に呼ぶので順が決まらない）"""

    def __init__(self, responses):
        self._responses = {model: list(queue) for model, queue in responses.items()}
        self.requests = []

    def converse(self, **kwargs):
        self.requests.append(kwargs)
        return self._responses[kwargs["modelId"]].pop(0)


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


def test_bedrock_mode_judges_in_two_steps_without_the_decisions_api(mocker):
    post = mocker.patch("app_inspect.services.violation_detector.requests.post")
    runtime = FakeRuntime(
        _tool_response({"decision": "warn", "candidates": ["11-v", "11-xiii"], "reason": "勧誘"}),
        _tool_response({"article_id": "11-v", "reason": "宗教の勧誘にあたる"}),
    )
    detector = ViolationDetector(
        openai_client=BedrockChatClient(runtime), judge_model=MODEL, detection_mode="bedrock",
    )

    result = detector.detect("週末に祈りの会を開きます")

    post.assert_not_called()
    assert [r["modelId"] for r in runtime.requests] == [MODEL, MODEL]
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


SECOND = "us.amazon.nova-micro-v1:0"
SAFE = {"decision": "safe", "candidates": [], "reason": "雑談"}
WARN = {"decision": "warn", "candidates": ["11-v"], "reason": "勧誘"}
PICKED = {"article_id": "11-v", "reason": "宗教の勧誘にあたる"}
NO_TOOL = {"output": {"message": {"content": [{"text": "safe"}]}}, "stopReason": "end_turn"}


def _detect(runtime, mode="bedrock"):
    return ViolationDetector(
        openai_client=BedrockChatClient(runtime), judge_model=MODEL, detection_mode=mode,
    ).detect("祈りの会に来てください")


@pytest.mark.parametrize("first, second", [(SAFE, WARN), (WARN, SAFE)])
def test_with_a_second_model_a_warning_from_either_one_stands(monkeypatch, first, second):
    monkeypatch.setenv("BEDROCK_SECOND_MODEL_ID", SECOND)
    runtime = ByModelRuntime({
        MODEL: [_tool_response(first), _tool_response(PICKED)],
        SECOND: [_tool_response(second)],
    })

    result = _detect(runtime)

    assert result.is_violation is True
    assert result.article_id == "11-v"
    asked = [r["modelId"] for r in runtime.requests]
    assert sorted(asked[:2]) == sorted([MODEL, SECOND]) and asked[2:] == [MODEL]


def test_the_two_models_are_asked_at_the_same_time(monkeypatch):
    # app_inspect は時間切れになると投稿が警告されないまま消えるので、2 つ目の分だけ待ち時間を足さない
    monkeypatch.setenv("BEDROCK_SECOND_MODEL_ID", SECOND)
    both_in_flight = threading.Barrier(2, timeout=2)

    class Runtime(ByModelRuntime):
        def converse(self, **kwargs):
            if kwargs["toolConfig"]["tools"][0]["toolSpec"]["name"] == "warn_decision_cands":
                both_in_flight.wait()  # 順に呼ぶと、相手が来ないまま時間切れになる
            return super().converse(**kwargs)

    runtime = Runtime({
        MODEL: [_tool_response(WARN), _tool_response(PICKED)],
        SECOND: [_tool_response(SAFE)],
    })

    assert _detect(runtime).is_violation is True


def test_with_a_second_model_both_safe_is_safe(monkeypatch):
    monkeypatch.setenv("BEDROCK_SECOND_MODEL_ID", SECOND)
    runtime = ByModelRuntime({MODEL: [_tool_response(SAFE)], SECOND: [_tool_response(SAFE)]})

    result = _detect(runtime)

    assert result.is_violation is False
    assert not result.reason.startswith("LLM判定エラー")


def test_one_failed_model_does_not_hide_the_warning_of_the_other(monkeypatch):
    monkeypatch.setenv("BEDROCK_SECOND_MODEL_ID", SECOND)
    runtime = ByModelRuntime({MODEL: [NO_TOOL, _tool_response(PICKED)], SECOND: [_tool_response(WARN)]})

    assert _detect(runtime).is_violation is True


def test_when_every_model_fails_it_is_a_failure(monkeypatch):
    monkeypatch.setenv("BEDROCK_SECOND_MODEL_ID", SECOND)

    result = _detect(ByModelRuntime({MODEL: [NO_TOOL], SECOND: [NO_TOOL]}))

    assert result.reason.startswith("LLM判定エラー")


def test_the_openai_fallback_route_ignores_the_second_model(monkeypatch):
    monkeypatch.setenv("BEDROCK_SECOND_MODEL_ID", SECOND)
    runtime = FakeRuntime(_tool_response(SAFE))

    _detect(runtime, mode="luna")

    assert [r["modelId"] for r in runtime.requests] == [MODEL]


def _first_stage_schema(runtime):
    request = next(r for r in runtime.requests
                   if r["toolConfig"]["tools"][0]["toolSpec"]["name"] == "warn_decision_cands")
    return request["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]


def test_bedrock_first_asks_what_the_poster_is_doing():
    # 実験 8: Nova は指定した順ではなく、キー名のハッシュの順に書く。summary はその先頭になるので、
    # 条文や理由の前に「投稿者自身が何をしているか」を 1 文で書かせられる。通報や相談を違反にしない狙い
    runtime = FakeRuntime(_tool_response(SAFE))

    _detect(runtime)

    schema = _first_stage_schema(runtime)
    assert list(schema["properties"])[0] == "summary"
    assert schema["properties"]["summary"]["type"] == "string"
    assert "投稿者自身" in schema["properties"]["summary"]["description"]
    assert set(schema["required"]) == {"summary", "decision", "candidates", "reason"}
    assert schema["properties"]["decision"]["enum"] == ["warn", "safe"]


def test_the_openai_route_does_not_ask_for_a_summary():
    # OpenAI の経路（予備）の判定は変えない
    runtime = FakeRuntime(_tool_response(SAFE))

    _detect(runtime, mode="luna")

    schema = _first_stage_schema(runtime)
    assert "summary" not in schema["properties"]
    assert set(schema["required"]) == {"decision", "candidates", "reason"}


def test_an_answer_that_leaves_out_the_summary_still_counts():
    # summary は判定には使わない。書き忘れた応答を失敗にして、警告を落とさない
    runtime = FakeRuntime(_tool_response(WARN), _tool_response(PICKED))

    result = _detect(runtime)

    assert result.is_violation is True
    assert result.article_id == "11-v"
