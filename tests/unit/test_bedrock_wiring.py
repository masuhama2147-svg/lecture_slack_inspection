"""DETECTION_MODE=bedrock のときに、各 Lambda が OpenAI ではなく Bedrock を呼ぶことのテスト。"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app_batch import handler as batch_handler
from app_inspect import handler as inspect_handler
from app_inspect.services.bedrock_client import bedrock_model_from_env
from app_inspect.services.models import ModerationResult
from common.observability import build_context

MODEL = "us.amazon.nova-micro-v1:0"
CLEAN = ModerationResult(
    is_violation=False, severity="low", categories=[], rationale="", recommended_reply="",
    confidence=0.1, article_id=None, method="Bedrock",
)


def _aws_context():
    return SimpleNamespace(aws_request_id="req-test", function_name="test")


@pytest.fixture
def bedrock_env(monkeypatch):
    monkeypatch.setenv("DETECTION_MODE", "bedrock")
    monkeypatch.setenv("BEDROCK_MODEL_ID", MODEL)


@pytest.mark.parametrize("mode", [None, "", "auto", "decisions", "luna"])
def test_no_bedrock_model_outside_bedrock_mode(monkeypatch, mode):
    monkeypatch.setenv("BEDROCK_MODEL_ID", MODEL)
    if mode is None:
        monkeypatch.delenv("DETECTION_MODE", raising=False)
    else:
        monkeypatch.setenv("DETECTION_MODE", mode)

    assert bedrock_model_from_env() is None


def test_bedrock_mode_without_a_model_id_is_an_error(monkeypatch):
    monkeypatch.setenv("DETECTION_MODE", " Bedrock ")
    monkeypatch.delenv("BEDROCK_MODEL_ID", raising=False)

    with pytest.raises(RuntimeError, match="BEDROCK_MODEL_ID"):
        bedrock_model_from_env()


def test_app_inspect_judges_with_bedrock(bedrock_env, mocker):
    client = object()
    mocker.patch("app_inspect.handler.BedrockChatClient", return_value=client)
    openai_cls = mocker.patch("app_inspect.handler.OpenAI")
    run = mocker.patch("app_inspect.handler.run_moderation", return_value=CLEAN)
    notion = MagicMock()
    notion.query_workspace_page_id.return_value = None

    context = build_context({}, _aws_context(), service="app_inspect")

    moderate = inspect_handler._build_moderation_executor(
        context, MagicMock(use_mock_openai=False), notion, "T1",
    )
    moderate("こんにちは")

    openai_cls.assert_not_called()
    assert run.call_args.args == (client, MODEL, "こんにちは")


def test_app_batch_judges_with_bedrock(bedrock_env, mocker):
    client = object()
    mocker.patch("app_batch.handler.BedrockChatClient", return_value=client)
    openai_cls = mocker.patch("app_batch.handler.OpenAI")
    run = mocker.patch("app_batch.handler.run_moderation", return_value=CLEAN)
    mocker.patch("app_batch.handler.load_config", return_value=MagicMock(
        use_mock_openai=False, max_messages_per_invoke=10, sleep_ms=0,
    ))
    mocker.patch("app_batch.handler.WebClient")
    mocker.patch("app_batch.handler.iter_channel_messages", return_value=[{"ts": "1.0", "text": "こんにちは"}])

    result = batch_handler.lambda_handler({"team_id": "T1", "channel_id": "C1", "dry_run": True}, _aws_context())

    assert result["ok"] is True and result["scanned"] == 1
    openai_cls.assert_not_called()
    assert run.call_args.args == (client, MODEL, "こんにちは")
