"""Provider routing: a model name to the client that reaches it.

As DRA_Uncertainty's ``reasoner_component/providers/routing.py``, with LiteLLM's own model names
instead of that project's deployment tables:

  * ``openrouter/<vendor>/<model>``  -> OpenRouter's endpoint + ``OPENROUTER_API_KEY`` (+ a provider
                                        pin, see ``_openrouter_provider_pin``)
  * any other LiteLLM name           -> as it is: ``anthropic/<model>`` (``ANTHROPIC_API_KEY``),
                                        ``openai/<model>`` (``OPENAI_API_KEY``), ...

``resolve_provider_config`` resolves a model name into a LiteLLM config dict; ``get_litellm_client``
wraps it in a ``LiteLLMClient``. Keys come from the environment (or ``.env``), never from the config.
"""

import os
from typing import Any, Dict, Optional

import litellm

from .litellm_client import LiteLLMClient

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _openrouter_provider_pin() -> Optional[Dict[str, Any]]:
    """OpenRouter's ``provider`` routing block from the environment.

    OpenRouter serves one slug from several hosts, which differ in reasoning-tag handling, tokenizer
    quirks and latency; auto-routing can move a long run onto another host halfway through. Pinning
    makes a run reproducible.

    ``OPENROUTER_PROVIDER_ORDER`` is a comma-separated preference list (e.g. ``"Parasail,CoreWeave"``).
    Fallbacks are disabled whenever an order is given, so an unavailable host fails loudly instead
    of silently rerouting; set ``OPENROUTER_ALLOW_FALLBACKS=1`` to keep them. Unset, this returns
    None and OpenRouter routes as it likes.
    """
    order = [h.strip() for h in os.getenv("OPENROUTER_PROVIDER_ORDER", "").split(",") if h.strip()]
    if not order:
        return None
    allow_fallbacks = os.getenv("OPENROUTER_ALLOW_FALLBACKS", "").lower() in ("1", "true", "yes")
    return {"order": order, "allow_fallbacks": allow_fallbacks}


def _assert_routable(config: Dict[str, Any], model_name: Optional[str]) -> None:
    """Fail at the start when LiteLLM cannot infer a provider for the model: a name with no
    recognised provider prefix (``qwen/qwen3-32b`` rather than ``openrouter/qwen/qwen3-32b``) would
    otherwise die deep inside LiteLLM on the first call. An offline string lookup, no network."""
    model = config.get("model")
    if not isinstance(model, str) or not model:
        return
    try:
        litellm.get_llm_provider(model, custom_llm_provider=config.get("custom_llm_provider"),
                                 api_base=config.get("api_base"))
    except Exception as exc:
        raise ValueError(f"LiteLLM cannot route model {model!r} (from model name {model_name!r}): no provider could "
                         f"be inferred. Prefix it with its provider, e.g. 'anthropic/{model}' or 'openrouter/{model}'. "
                         f"Providers: https://docs.litellm.ai/docs/providers") from exc


def resolve_provider_config(model_name: Optional[str] = None, **kwargs) -> Dict[str, Any]:
    """*model_name* as a LiteLLM config dict; *kwargs* (temperature, max_tokens, api_base, ...) go on
    top. An ``api_base`` or ``api_key`` of None is left out."""
    config: Dict[str, Any] = {}
    if model_name and model_name.startswith("openrouter/"):
        config["model"] = model_name
        config["api_base"] = OPENROUTER_BASE_URL
        if api_key := os.getenv("OPENROUTER_API_KEY"):
            config["api_key"] = api_key
        # Ask for the chain of thought back (OpenRouter withholds it by default on reasoning
        # models); ``disable_thinking`` switches the reasoning itself off.
        extra_body: Dict[str, Any] = {"reasoning": {"enabled": True}}
        if provider := _openrouter_provider_pin():
            extra_body["provider"] = provider
        config["extra_body"] = extra_body
    elif model_name:
        config["model"] = model_name
    config.update({k: v for k, v in kwargs.items() if not (k in ("api_base", "api_key") and v is None)})
    if "model" not in config:
        raise ValueError("no model: give a model name, or model= directly")
    _assert_routable(config, model_name)
    return config


def get_litellm_client(model_name: Optional[str] = None, **kwargs) -> LiteLLMClient:
    """A ``LiteLLMClient`` for *model_name* (see ``resolve_provider_config``)."""
    return LiteLLMClient(resolve_provider_config(model_name, **kwargs))
