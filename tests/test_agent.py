import json
import os
from unittest.mock import patch

from src.agent.assistant import answer_question, generate_grounded_response


def test_assistant_returns_missing_stop_without_inventing_count():
    answer = answer_question("forecast for fictional stop XYZ")
    assert "no matching" in answer.lower() or "known stop" in answer.lower() or "not present" in answer.lower()


def test_assistant_bus_status_reports_missing_bus():
    answer = answer_question("status of bus UNKNOWN")
    assert "no matching" in answer.lower() or "not present" in answer.lower()


def test_grounded_provider_falls_back_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    facts = "R01-B01 is active. Synthetic demonstration only."
    assert generate_grounded_response("bus status", facts) == facts


def test_grounded_provider_calls_verified_context(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": "R01-B01 is active."}}]}
            ).encode("utf-8")

    def fake_urlopen(request, timeout):
        payload = json.loads(request.data.decode("utf-8"))
        assert payload["model"] == "test-model"
        assert "R01-B01 is active" in payload["messages"][1]["content"]
        return Response()

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        result = generate_grounded_response(
            "What is bus R01-B01 status?",
            "R01-B01 is active. Synthetic demonstration only.",
        )
    assert "R01-B01 is active" in result
    assert "synthetic" in result.lower()


def test_gemini_provider_uses_gemini_defaults(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    from src.agent.assistant import _get_genai_config

    config = _get_genai_config()
    assert config["provider"] == "gemini"
    assert "generativelanguage.googleapis.com" in config["base_url"]
    assert config["model"] == "gemini-2.5-flash"
