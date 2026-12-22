"""The LLMs of the pipeline: one interface, two backends, chosen per run.

    api    a hosted model through litellm (OpenRouter, Anthropic, OpenAI, ...)     llm/api.py
    vllm   a model served by vLLM on this node's GPUs, or a server already running  llm/vllm.py, server.py

Ported (cut down) from DRA_Uncertainty's ``reasoner_component``. A stage opens its model with
``open_generator(cfg)``, a context manager: with backend vllm and no ``api_base`` it starts the
server and stops it when the block ends.

The options are the config's ``llm`` section; the command line overrides them (``--model``,
``--backend``, ``--workers``):

    model         api: litellm's name (openrouter/<vendor>/<model>, anthropic/<model>, ...);
                  vllm: the Hugging Face id (a "vllm/" prefix is dropped)
    backend       api | vllm; null: from the model's name (``backend_of``). Stage reference opens no
                  model at all without a backend
    api_base      a running OpenAI-compatible server (vllm) or a proxy (api); nothing is started
    temperature, max_tokens, max_retries, timeout, thinking (false: a reasoning model's thinking off)
    workers       calls at once
    vllm          the server: python, port, tensor_parallel_size, max_model_len, max_num_seqs,
                  gpu_memory_utilization, enable_prefix_caching, extra_args, health_timeout
"""

import json
from contextlib import ExitStack, contextmanager
from typing import Iterator

from llm.base import Generator

CALL_KEYS = ("temperature", "max_tokens", "max_retries", "timeout", "thinking")

_open: dict[str, Generator] = {}
_stack = ExitStack()


def shared(cfg: dict, say=print) -> Generator:
    """The generator of ``cfg``, opened once per run and kept for the next stage or dataset that asks for
    the same model (a vLLM server starts once); ``close_shared`` closes them all (the runner, at the end)."""
    key = json.dumps({k: cfg.get(k) for k in ("model", "backend", "api_base", *CALL_KEYS, "vllm")},
                     sort_keys=True, default=str)
    if key not in _open:
        _open[key] = _stack.enter_context(open_generator(cfg, say=say))
    return _open[key]


def close_shared() -> None:
    _open.clear()
    _stack.close()


API_PREFIXES = ("openrouter/", "anthropic/", "openai/", "azure/", "gemini/", "vertex_ai/", "bedrock/", "mistral/",
                "together_ai/", "groq/", "deepseek/", "claude-", "gpt-")


def backend_of(cfg: dict) -> str:
    """``backend``, else from the model's name: a litellm provider prefix (openrouter/, anthropic/, ...)
    -> api; anything else (a Hugging Face id, "vllm/<id>") -> vllm."""
    model = cfg.get("model") or ""
    backend = (cfg.get("backend") or ("api" if model.startswith(API_PREFIXES) else "vllm")).lower()
    if backend not in ("api", "vllm"):
        raise ValueError(f"llm.backend: {backend!r} (api | vllm)")
    return backend


def describe(cfg: dict) -> dict:
    """What the funnel records of the model: no keys, no paths."""
    return {"model": cfg.get("model"), "backend": backend_of(cfg),
            **{k: cfg.get(k) for k in CALL_KEYS if k in cfg}}


@contextmanager
def open_generator(cfg: dict, say=print) -> Iterator[Generator]:
    model = cfg.get("model")
    if not model:
        raise ValueError("no LLM set: give --model, or llm.model in the config")
    backend = backend_of(cfg)
    call = {k: cfg[k] for k in CALL_KEYS if cfg.get(k) is not None}
    if backend == "api":
        from llm.api import APIGenerator
        gen = APIGenerator(model, api_base=cfg.get("api_base"), **call)
        try:
            yield gen
        finally:
            gen.close()
        return
    from llm.vllm import VLLMGenerator
    name = model.removeprefix("vllm/")
    if cfg.get("api_base"):
        gen = VLLMGenerator(name, cfg["api_base"], **call)
        try:
            yield gen
        finally:
            gen.close()
        return
    from llm.server import serve
    with serve(name, cfg.get("vllm") or {}, say=say) as api_base:
        gen = VLLMGenerator(name, api_base, **call)
        try:
            yield gen
        finally:
            gen.close()
