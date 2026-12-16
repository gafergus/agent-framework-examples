from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from dotenv import find_dotenv, load_dotenv

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_MAX_TOKENS = 16000

# Models that support the server-side refusal fallback.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS = frozenset(
    {
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
    }
)


class LLMError(RuntimeError):
    """
    The model returned something the agent cannot use.
    """


@dataclass
class Usage:
    """
    Counts LLM calls and tokens.

    :param calls: Number of API calls
    :param input_tokens: Total input tokens
    :param output_tokens: Total output tokens
    """

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def as_dict(self) -> dict[str, int]:
        """
        Convert the counts to a dictionary.

        :return: The call and token counts
        """
        return {
            "llm_calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


def make_client() -> Any:
    """
    Build an Anthropic client from the environment after loading .env.

    :return: An Anthropic client
    """
    load_dotenv(find_dotenv(usecwd=True))  # .env in or above the working directory
    import anthropic

    return anthropic.Anthropic()


def text_of(response: Any) -> str:
    """
    Join the text blocks of a response, skipping thinking and tool blocks.

    :param response: A Messages API response
    :return: The reply text
    """
    return "\n".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    ).strip()


class LLM:
    """
    Wrapper around the Anthropic client shared by every framework.

    It keeps model choice, refusal handling and usage counting in one place.
    """

    def __init__(self, client: Any = None, model: str | None = None, effort: str | None = None):
        """
        Initialize the wrapper.

        :param client: An Anthropic client, or a fake with the same interface
        :param model: Model ID, defaults to $ANTHROPIC_MODEL or claude-opus-5-5
        :param effort: Optional output_config effort value
        """
        self.client: Any = client if client is not None else make_client()
        self.model: str = model or os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL
        self.effort: str | None = effort or os.getenv("ANTHROPIC_EFFORT") or None
        self.usage: Usage = Usage()

    def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> Any:
        """
        Send one Messages API request and count its usage.

        :param system: System prompt
        :param messages: Conversation messages
        :param tools: Tool definitions, if any
        :param max_tokens: Maximum tokens in the reply
        :return: The API response
        :raises LLMError: when the model declines the request
        """
        request_args: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
        }
        if tools:
            request_args["tools"] = tools
        if self.effort:
            request_args["output_config"] = {"effort": self.effort}

        if self.model in FALLBACK_MODELS:
            response = self.client.beta.messages.create(
                betas=[FALLBACK_BETA], fallbacks="default", **request_args
            )
        else:
            response = self.client.messages.create(**request_args)

        self.usage.calls += 1
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.usage.input_tokens += getattr(usage, "input_tokens", 0) or 0
            self.usage.output_tokens += getattr(usage, "output_tokens", 0) or 0

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) or "unspecified"
            raise LLMError(f"The model declined the request (refusal category: {category}).")
        return response

    def ask(self, system: str, prompt: str, max_tokens: int = DEFAULT_MAX_TOKENS) -> str:
        """
        Send one user prompt and return the reply text.

        :param system: System prompt
        :param prompt: User prompt
        :param max_tokens: Maximum tokens in the reply
        :return: The reply text
        """
        response = self.create(
            system=system,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
        return text_of(response)
