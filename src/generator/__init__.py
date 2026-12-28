"""LLM generator component: every LLM call of the project goes through here.

The same setup as DRA_Uncertainty's ``reasoner_component``, without what only its agents use (tool
calls, stop patterns, rerankers, sharing a GPU with a retriever). Every generator implements
``BaseGenerator`` (base.py); there are two kinds, both in ``providers/``:

  providers/api.py   ``APIGenerator``   hosted APIs through LiteLLM (OpenRouter, Anthropic, ...)
  providers/vllm.py  ``VLLMGenerator``  a self-hosted vLLM server (every local model)

``create_generator(model_name)`` (factory.py) picks the right one; ``shared(cfg)`` opens the one of
the config's ``llm`` section once per run, starting its vLLM server when it needs one.

  providers/    the generators and how a call reaches its provider: model-name routing and the
                ``LiteLLMClient`` transport
  vllm_server/  the vLLM servers: their registry (``SERVERS``), starting and stopping them, and
                ``python -m generator.vllm_server``
"""

from .base import BaseGenerator, is_item_error
from .factory import (backend_of, close_shared, create_generator, describe, disable_native_thinking, open_generator,
                      shared)

__all__ = ["BaseGenerator", "is_item_error", "create_generator", "disable_native_thinking", "open_generator", "shared", "close_shared",
           "backend_of", "describe"]
