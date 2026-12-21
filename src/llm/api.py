"""``APIGenerator``: a hosted model through litellm (OpenRouter, Anthropic, OpenAI, ...).

Ported from DRA_Uncertainty (src/reasoner_component/providers/{api,routing,litellm_client}.py), cut
down. The model name is litellm's: ``openrouter/<vendor>/<model>`` (``OPENROUTER_API_KEY``),
``anthropic/<model>`` (``ANTHROPIC_API_KEY``), ``openai/<model>`` (``OPENAI_API_KEY``), ... The key
comes from the environment or the project's .env (utils/paths.py loads it), never from the config.

``OPENROUTER_PROVIDER_ORDER`` (comma-separated hosts) pins OpenRouter's routing, so a run does not
move to another host halfway; fallbacks are then off unless ``OPENROUTER_ALLOW_FALLBACKS=1``.
"""

import os
import time
from typing import Any

from llm.base import Generator, T, json_schema_format, parse_json, reply_text
from utils.token_meter import TokenMeter


def _openrouter_extra() -> dict[str, Any]:
    order = [h.strip() for h in os.getenv("OPENROUTER_PROVIDER_ORDER", "").split(",") if h.strip()]
    if not order:
        return {}
    return {"provider": {"order": order,
                         "allow_fallbacks": os.getenv("OPENROUTER_ALLOW_FALLBACKS", "").lower() in ("1", "true", "yes")}}


class APIGenerator(Generator):
    backend = "api"

    def __init__(self, model: str, *, temperature: float = 0.0, max_tokens: int = 2000, max_retries: int = 3,
                 timeout: float = 120.0, thinking: bool = False, api_base: str | None = None, **params: Any):
        import litellm

        try:   # fail at start, not on the first call, when litellm cannot route the name
            litellm.get_llm_provider(model, api_base=api_base)
        except Exception as e:
            raise ValueError(f"litellm cannot route model {model!r}: prefix it with its provider, "
                             f"e.g. openrouter/{model} or anthropic/{model}") from e
        self.model = model
        self.token_meter = TokenMeter()
        self._retries = max_retries
        self._params: dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens, "timeout": timeout,
                                        **({"api_base": api_base} if api_base else {}), **params}
        if model.startswith("openrouter/"):
            extra = _openrouter_extra()
            if not thinking:
                extra["reasoning"] = {"enabled": False}
            if extra:
                self._params["extra_body"] = {**extra, **(self._params.get("extra_body") or {})}
        self._schema_ok = bool(litellm.supports_response_schema(model=model))

    def _call(self, messages: list[dict[str, Any]], **params: Any):
        import litellm

        for attempt in range(self._retries + 1):
            try:
                response = litellm.completion(model=self.model, messages=messages, **{**self._params, **params})
                self.token_meter.record_usage(getattr(response, "usage", None))
                return response
            except (litellm.BadRequestError, litellm.AuthenticationError, litellm.NotFoundError):
                raise           # retrying does not help
            except Exception:
                if attempt == self._retries:
                    raise
                time.sleep(min(2 ** attempt, 30))
        raise AssertionError("unreachable")

    def complete(self, messages: list[dict[str, Any]], **params: Any) -> str:
        r = self._call(messages, **params)
        choice = r.choices[0]
        return reply_text(choice.message, choice.finish_reason, self.model)

    def complete_json(self, messages: list[dict[str, Any]], schema: type[T], **params: Any) -> T:
        if self._schema_ok:
            params = {"response_format": json_schema_format(schema), **params}
        return parse_json(self.complete(messages, **params), schema)
