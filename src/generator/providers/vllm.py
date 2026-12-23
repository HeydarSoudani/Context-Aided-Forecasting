"""``VLLMGenerator``: a self-hosted vLLM server behind ``BaseGenerator``.

As DRA_Uncertainty's ``reasoner_component/providers/vllm.py``, without tool calls and stop patterns.
Talks to the server's OpenAI-compatible API with the OpenAI SDK. The servers themselves (their
settings, starting and stopping them) are in ``generator.vllm_server``. A structured reply uses
vLLM's guided decoding on the schema, so it always parses.
"""

from typing import Any, Dict, List, Optional, Type

from openai import OpenAI

from utils.token_meter import TokenMeter

from ..base import BaseGenerator, T, json_schema_format, parse_structured, reply_text
from ..vllm_server.registry import bare_model_name, require_spec

# Parameters the OpenAI SDK takes; any other one is a vLLM extension (top_k, min_p,
# repetition_penalty, chat_template_kwargs, ...) and goes in extra_body.
OPENAI_CHAT_PARAMS = frozenset({
    "temperature", "top_p", "max_tokens", "max_completion_tokens", "stop", "seed", "n",
    "presence_penalty", "frequency_penalty", "logit_bias", "logprobs", "top_logprobs",
    "response_format", "user", "timeout",
})


def _merge_extra_body(defaults: Optional[Dict[str, Any]], call: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The call's ``extra_body`` over the defaults'; ``chat_template_kwargs`` merged key by key (a
    per-call one keeps ``disable_thinking``'s switch)."""
    body = {**(defaults or {}), **(call or {})}
    template = {**((defaults or {}).get("chat_template_kwargs") or {}),
                **((call or {}).get("chat_template_kwargs") or {})}
    if template:
        body["chat_template_kwargs"] = template
    return body


class VLLMGenerator(BaseGenerator):
    """``BaseGenerator`` over a vLLM server's OpenAI-compatible API.

    Args:
        model_name:  The served model (a ``vllm/`` prefix is dropped).
        api_base:    The server; by default the registered server of the model.
        temperature, max_tokens, **params:  Default request parameters, each overridable per call.
                     OpenAI ones (top_p, stop, ...) go in the request, vLLM's own (top_k, min_p,
                     repetition_penalty, ...) in ``extra_body``.
        timeout:     Seconds per request (``request_timeout``, the API backend's name for it, is
                     taken too).
        max_retries: Retries, with exponential backoff (the SDK's), of a failed connection, a
                     timeout, a 408, 409, 429 or a 5xx reply. Any other error, a prompt past the
                     context window among them, raises at once.

    Thread-safe: the calls share one connection pool.
    """

    backend = "vllm"

    def __init__(self, model_name: str, api_base: Optional[str] = None, api_key: str = "EMPTY", *,
                 temperature: float = 0.0, max_tokens: int = 4000, timeout: float = 600.0, max_retries: int = 5,
                 **params: Any):
        self.model_name = bare_model_name(model_name)
        if api_base is None:
            api_base = require_spec(self.model_name).api_base
        self.api_base = api_base.rstrip("/")
        self.token_meter = TokenMeter()
        # The finish reason of the last plain completion, None before any.
        self.last_finish_reason: Optional[str] = None
        if "request_timeout" in params:
            timeout = params.pop("request_timeout")
        self._params: Dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens, **params}
        self._sync = OpenAI(base_url=self.api_base, api_key=api_key, timeout=timeout, max_retries=max_retries)

    def disable_thinking(self) -> "VLLMGenerator":
        """Switch the model's own reasoning off for every call (the chat template's
        ``enable_thinking``); returns the generator."""
        return self.set_extra_body(chat_template_kwargs={"enable_thinking": False})

    def set_extra_body(self, **fields: Any) -> "VLLMGenerator":
        """Merge *fields* into the ``extra_body`` of every call; returns the generator."""
        self._params["extra_body"] = _merge_extra_body(self._params.get("extra_body"), fields)
        return self

    def complete(self, messages: List[Dict[str, Any]], **kwargs) -> str:
        """The reply text to *messages*, its thinking dropped."""
        response = self._sync.chat.completions.create(**self._request(messages, kwargs))
        self.token_meter.record_usage(response.usage)
        choice = response.choices[0]
        self.last_finish_reason = choice.finish_reason
        return reply_text(choice.message, choice.finish_reason, self.model_name)

    def complete_with_structured_output(self, messages: List[Dict[str, Any]], response_format: Type[T], **kwargs) -> T:
        """The reply to *messages* parsed into *response_format* (guided decoding on its schema)."""
        return parse_structured(self.complete(messages, response_format=json_schema_format(response_format), **kwargs),
                                response_format)

    def cleanup(self) -> None:
        self._sync.close()

    def _request(self, messages: List[Dict[str, Any]], params: Dict[str, Any]) -> Dict[str, Any]:
        """The SDK arguments of one call: the defaults with the call's *params* on top; what the SDK
        does not take goes in ``extra_body``."""
        merged = {**self._params, **params}
        if "request_timeout" in merged:
            merged["timeout"] = merged.pop("request_timeout")
        extra = _merge_extra_body(self._params.get("extra_body"), params.get("extra_body"))
        merged.pop("extra_body", None)
        request: Dict[str, Any] = {"model": self.model_name, "messages": messages}
        for key, value in merged.items():
            if value is None:
                continue
            if key in OPENAI_CHAT_PARAMS:
                request[key] = value
            else:
                extra[key] = value
        if extra:
            request["extra_body"] = extra
        return request
