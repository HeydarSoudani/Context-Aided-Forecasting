"""``VLLMGenerator``: a self-hosted vLLM server, through its OpenAI-compatible API.

Ported from DRA_Uncertainty (src/reasoner_component/providers/vllm.py), cut down. JSON replies use
vLLM's guided decoding on the schema, so they always parse. ``thinking: false`` switches a
reasoning model's thinking off through the chat template (``enable_thinking``). The server itself
is started by ``llm/server.py``.
"""

from typing import Any

from openai import OpenAI

from llm.base import Generator, T, json_schema_format, parse_json, reply_text
from utils.token_meter import TokenMeter

# The OpenAI SDK's own request fields; anything else (top_k, min_p, chat_template_kwargs, ...) is vLLM's
# and goes in extra_body.
OPENAI_FIELDS = frozenset({"temperature", "top_p", "max_tokens", "stop", "seed", "n", "presence_penalty",
                           "frequency_penalty", "response_format", "timeout"})


class VLLMGenerator(Generator):
    backend = "vllm"

    def __init__(self, model: str, api_base: str, *, temperature: float = 0.0, max_tokens: int = 2000,
                 max_retries: int = 3, timeout: float = 600.0, thinking: bool = False, **params: Any):
        self.model = model.removeprefix("vllm/")
        self.api_base = api_base.rstrip("/")
        self.token_meter = TokenMeter()
        self._params: dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens, **params}
        if not thinking:
            self._params["chat_template_kwargs"] = {"enable_thinking": False}
        # retries of a dropped connection, a timeout, a 429 or a 5xx reply (the SDK's backoff)
        self._client = OpenAI(base_url=self.api_base, api_key="EMPTY", timeout=timeout, max_retries=max_retries)

    def _request(self, messages: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, Any]:
        merged = {**self._params, **params}
        request: dict[str, Any] = {"model": self.model, "messages": messages}
        extra: dict[str, Any] = {}
        for k, v in merged.items():
            if v is not None:
                (request if k in OPENAI_FIELDS else extra)[k] = v
        if extra:
            request["extra_body"] = extra
        return request

    def complete(self, messages: list[dict[str, Any]], **params: Any) -> str:
        r = self._client.chat.completions.create(**self._request(messages, params))
        self.token_meter.record_usage(r.usage)
        choice = r.choices[0]
        return reply_text(choice.message, choice.finish_reason, self.model)

    def complete_json(self, messages: list[dict[str, Any]], schema: type[T], **params: Any) -> T:
        params = {"response_format": json_schema_format(schema), **params}
        return parse_json(self.complete(messages, **params), schema)

    def close(self) -> None:
        self._client.close()
