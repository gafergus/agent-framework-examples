from types import SimpleNamespace

import pytest

from agent_frameworks.llm import DEFAULT_MODEL, FALLBACK_BETA, LLM, LLMError, text_of

from .conftest import ScriptedClient, text_response


def test_text_of_skips_thinking_and_tool_blocks():
    """
    Check that response text skips thinking and tool use blocks.
    """
    response = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking="secret"),
            SimpleNamespace(type="text", text="first"),
            SimpleNamespace(type="tool_use", name="x", input={}, id="t1"),
            SimpleNamespace(type="text", text="second"),
        ]
    )
    assert text_of(response) == "first\nsecond"


def test_default_model_uses_beta_endpoint_with_refusal_fallback():
    """
    Check that the default model uses the beta endpoint with the refusal fallback.
    """
    client = ScriptedClient({"": [text_response("hi")]})
    calls: list[str] = []
    client.messages.create = lambda **kwargs: calls.append("plain")
    llm = LLM(client=client)
    assert llm.model == DEFAULT_MODEL
    assert llm.ask("system", "prompt") == "hi"
    request = client.requests[0]
    assert request["betas"] == [FALLBACK_BETA]
    assert request["fallbacks"] == "default"
    assert "temperature" not in request  # rejected by current models
    assert calls == []


def test_other_models_use_plain_endpoint(monkeypatch):
    """
    Check that other models use the plain messages endpoint.

    :param monkeypatch: Pytest fixture to set the model in the environment
    """
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
    client = ScriptedClient({"": [text_response("hi")]})
    client.beta.messages.create = lambda **kwargs: pytest.fail("beta endpoint used")
    llm = LLM(client=client)
    llm.ask("system", "prompt")
    assert client.requests[0]["model"] == "claude-haiku-5-5"
    assert "fallbacks" not in client.requests[0]


def test_effort_and_tools_are_passed_through():
    """
    Check that effort and tools are passed through to the request.
    """
    client = ScriptedClient({"": [text_response("ok")]})
    llm = LLM(client=client, effort="low")
    llm.create(system="s", messages=[{"role": "user", "content": "x"}], tools=[{"name": "t"}])
    request = client.requests[0]
    assert request["output_config"] == {"effort": "low"}
    assert request["tools"] == [{"name": "t"}]


def test_usage_is_counted():
    """
    Check that calls and tokens are counted across requests.
    """
    client = ScriptedClient({"": [text_response("a"), text_response("b")]})
    llm = LLM(client=client)
    llm.ask("s", "1")
    llm.ask("s", "2")
    assert llm.usage.as_dict() == {"llm_calls": 2, "input_tokens": 200, "output_tokens": 40}


def test_refusal_raises():
    """
    Check that a refusal raises an LLMError.
    """
    refusal = text_response("")
    refusal.stop_reason = "refusal"
    llm = LLM(client=ScriptedClient({"": [refusal]}))
    with pytest.raises(LLMError, match="declined"):
        llm.ask("s", "p")
