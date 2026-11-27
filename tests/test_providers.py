import io
import json
from unittest.mock import patch

import pytest

from pipeline.common import Client


@pytest.mark.parametrize("provider", ["openai", "anthropic", "llama-phi"])
def test_structured_verdict_and_accounting(monkeypatch, provider):
    monkeypatch.setenv("JUDGE_PROVIDER", provider)
    monkeypatch.setenv("JUDGE_BASE_URL", "http://localhost:9999")
    monkeypatch.setenv("JUDGE_MODEL", "fixture")
    monkeypatch.setenv("JUDGE_INPUT_USD_PER_M", "1")
    monkeypatch.setenv("JUDGE_OUTPUT_USD_PER_M", "2")
    schema = {
        "type": "object",
        "properties": {"pass": {"type": "boolean"}},
        "required": ["pass"],
    }
    result = {"pass": True}

    def respond(request, timeout):
        assert timeout > 0
        body = json.loads(request.data)
        if provider == "openai":
            assert body["response_format"]["json_schema"]["schema"] == schema
            data = {
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
                "choices": [{"message": {"content": json.dumps(result)}}],
            }
        elif provider == "anthropic":
            assert body["tools"][0]["input_schema"] == schema
            data = {
                "usage": {"input_tokens": 10, "output_tokens": 4},
                "content": [{"type": "tool_use", "input": result}],
            }
        else:
            assert (
                request.full_url.endswith("/completion")
                and body["json_schema"] == schema
            )
            data = {
                "tokens_evaluated": 10,
                "tokens_predicted": 4,
                "content": json.dumps(result),
            }
        return io.BytesIO(json.dumps(data).encode())

    with patch("urllib.request.urlopen", side_effect=respond):
        text, usage = Client("JUDGE").call(
            "Grade the reply", {"input": "Example"}, 60, schema
        )
    assert json.loads(text) == result
    assert usage["usd"] == pytest.approx(18 / 1e6)
