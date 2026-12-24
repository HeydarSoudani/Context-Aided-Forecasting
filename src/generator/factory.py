"""Picking and building a generator, and opening the one of a run.

``create_generator``         a model name -> the right ``BaseGenerator``
``disable_native_thinking``  switch a generator's own reasoning off
``open_generator``           the generator of the config's ``llm`` section for a ``with`` block: with
                             backend vllm and no ``api_base`` it starts the model's server and stops
                             it when the block ends
``shared`` / ``close_shared``  the same, opened once per run and kept for the next stage or dataset

Two backends, each behind ``BaseGenerator``:
  * ``api``   -> ``APIGenerator``   hosted: OpenRouter, Anthropic, OpenAI, ...  (providers/api.py)
  * ``vllm``  -> ``VLLMGenerator``  a self-hosted vLLM server                   (providers/vllm.py)

The options are the config's ``llm`` section; the model, the backend and the calls at once
come from the command line (``--llm-model``, ``--llm-backend``, ``--llm-workers``):

    model         api: LiteLLM's name (openrouter/<vendor>/<model>, anthropic/<model>, ...);
                  vllm: the Hugging Face id (a "vllm/" prefix is dropped)
    backend       api | vllm; null: from the model's name (``backend_of``)
    api_base      a running OpenAI-compatible server (vllm) or a proxy (api); nothing is started
    temperature, max_tokens, timeout, thinking (false: a reasoning model's thinking off)
    max_retries   vllm: the SDK's retries of a request (api: the transport's own backoff)
    workers       calls at once; 0 = auto (pipeline/llm_calls.py)
    vllm          the server (vllm_server/registry.py ``spec_for``, process.py): python, port,
                  tensor_parallel_size, data_parallel_size, max_model_len, max_num_seqs,
                  gpu_memory_utilization, enable_prefix_caching, extra_args, health_timeout
"""

import json
from contextlib import ExitStack, contextmanager
from typing import Iterator, Optional

from .base import BaseGenerator

CALL_KEYS = ("temperature", "max_tokens", "max_retries", "timeout", "thinking")

API_PREFIXES = ("openrouter/", "anthropic/", "openai/", "azure/", "gemini/", "vertex_ai/", "bedrock/", "mistral/",
                "together_ai/", "groq/", "deepseek/", "claude-", "gpt-")


# ── Building a generator ────────────────────────────────────────────────────

def create_generator(model_name: str, backend: Optional[str] = None, **kwargs) -> BaseGenerator:
    """The generator for *model_name*.

    Args:
        model_name: ``vllm/<model>`` or a Hugging Face id -> vllm; a LiteLLM provider prefix
            (``openrouter/...``, ``anthropic/...``) -> api.
        backend: ``"api"`` / ``"vllm"``, overriding the inference.
        **kwargs: Passed to the generator's constructor.
    """
    backend = backend_of({"model": model_name, "backend": backend})
    if backend == "api":
        from .providers.api import APIGenerator
        return APIGenerator(model_name, **kwargs)
    from .providers.vllm import VLLMGenerator
    return VLLMGenerator(model_name, **kwargs)


def disable_native_thinking(generator):
    """Switch *generator*'s own reasoning off for every call; returns it. For models that must
    answer in plain text or JSON within a token budget: with reasoning on, a thinking model can
    spend the whole budget before writing the answer."""
    return generator.disable_thinking()


# ── The config's ``llm`` section ────────────────────────────────────────────

def backend_of(cfg: dict) -> str:
    """``backend``, else from the model's name: a LiteLLM provider prefix (openrouter/, anthropic/,
    ...) -> api; anything else (a Hugging Face id, "vllm/<id>") -> vllm."""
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
def open_generator(cfg: dict, say=print) -> Iterator[BaseGenerator]:
    """The generator of *cfg* for the ``with`` block. Its ``server`` is the vLLM server the block
    started for it (None: a hosted API, or a server already running at ``api_base``)."""
    model = cfg.get("model")
    if not model:
        raise ValueError("no LLM set: give --llm-model")
    backend = backend_of(cfg)
    call = {k: cfg[k] for k in ("temperature", "max_tokens", "timeout") if cfg.get(k) is not None}
    with ExitStack() as stack:
        if backend == "api":
            gen = create_generator(model, "api", api_base=cfg.get("api_base"), **call)
        else:
            if cfg.get("max_retries") is not None:
                call["max_retries"] = cfg["max_retries"]
            api_base, server = cfg.get("api_base"), None
            if not api_base:
                from .vllm_server import serve, spec_for
                opts = cfg.get("vllm") or {}
                server = stack.enter_context(serve(
                    spec_for(model, opts), tp=opts.get("tensor_parallel_size"), dp=opts.get("data_parallel_size"),
                    python=opts.get("python"), health_timeout=float(opts.get("health_timeout") or 1200), say=say))
                api_base = server.api_base
            gen = create_generator(model, "vllm", api_base=api_base, **call)
            gen.server = server
        stack.callback(gen.cleanup)
        if not cfg.get("thinking"):
            disable_native_thinking(gen)
        yield gen


_open: dict[str, BaseGenerator] = {}
_servers: list[tuple[dict, BaseGenerator]] = []   # those that started a vLLM server, with their cfg
_stack = ExitStack()


def shared(cfg: dict, say=print) -> BaseGenerator:
    """The generator of *cfg*, opened once per run and kept for the next stage or dataset that asks
    for the same model (a vLLM server starts once); ``close_shared`` closes them all (the runner, at
    the end)."""
    key = json.dumps({k: cfg.get(k) for k in ("model", "backend", "api_base", *CALL_KEYS, "vllm")},
                     sort_keys=True, default=str)
    if key not in _open:
        # the same model with other call settings: on the server that already runs for it
        same = next((g for c, g in _servers if all(c.get(k) == cfg.get(k) for k in ("model", "backend", "vllm"))), None)
        if same is not None and not cfg.get("api_base"):
            _open[key] = _stack.enter_context(open_generator({**cfg, "api_base": same.api_base}, say=say))
            _open[key].server = same.server
        else:
            _open[key] = _stack.enter_context(open_generator(cfg, say=say))
            if getattr(_open[key], "server", None) is not None:
                _servers.append((cfg, _open[key]))
    return _open[key]


def close_shared() -> None:
    _open.clear()
    _servers.clear()
    _stack.close()
