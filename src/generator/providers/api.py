"""``APIGenerator``: hosted APIs (OpenRouter, Anthropic, OpenAI, ...) behind ``BaseGenerator``.

The model name is LiteLLM's (``providers.routing.resolve_provider_config``); every call goes through
a ``LiteLLMClient`` (``providers.litellm_client``), which retries what is worth retrying.
"""

from typing import Any, Dict, List, Type

from ..base import BaseGenerator, T
from .routing import get_litellm_client


class APIGenerator(BaseGenerator):
    """A hosted-API model.

    Args:
        model_name:  ``openrouter/<vendor>/<model>``, ``anthropic/<model>``, ...
        temperature, max_tokens, **kwargs:  Default request parameters, passed to LiteLLM (top_p,
                     timeout, api_base, ...); each call can override them.
    """

    backend = "api"

    def __init__(self, model_name: str, temperature: float = 0.0, max_tokens: int = 4000, **kwargs):
        self.model_name = model_name
        self._client = get_litellm_client(model_name=model_name, temperature=temperature, max_tokens=max_tokens, **kwargs)

    @property
    def token_meter(self):
        """Cumulative token usage of every call."""
        return self._client.token_meter

    def disable_thinking(self) -> "APIGenerator":
        self._client.disable_thinking()
        return self

    def complete(self, messages: List[Dict[str, Any]], **kwargs) -> str:
        return self._client.complete(messages, **kwargs)

    def complete_with_structured_output(self, messages: List[Dict[str, Any]], response_format: Type[T], **kwargs) -> T:
        return self._client.complete_with_structured_output(messages, response_format, **kwargs)

    def cleanup(self) -> None:
        self._client.cleanup()
