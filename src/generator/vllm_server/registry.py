"""The vLLM server registry: how every self-hosted model is served.

As DRA_Uncertainty's ``reasoner_component/vllm_server/registry.py``. ``ServerSpec`` is one model's
server settings; ``SERVERS`` indexes the specs by the model name a client sends. To serve a new
model well, add its spec to ``_SPECS``. A model without one is still served: ``spec_for`` builds its
spec from the config's ``llm.vllm`` (no weight size: TP is then ``tensor_parallel_size``, else every
GPU, one copy).

The config's ``llm.vllm`` overrides a registered spec, key by key (null: the spec's):
    port, max_model_len, max_num_seqs, gpu_memory_utilization, enable_prefix_caching, extra_args (added)
and sets how the server is run (process.py): python, tensor_parallel_size, data_parallel_size,
health_timeout.

Importing this module starts nothing and imports neither ``vllm`` nor ``torch``.
"""

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path

from utils.paths import REPO_ROOT

LOG_DIR = Path(os.environ.get("CAF_VLLM_LOG_DIR", REPO_ROOT / "script_logging"))

# One port per role. In a Slurm job the ports are a block of the job's own, the same in every process
# of the job: two jobs on one node never share a server. The block lies in 20000-32767, above sshd's
# X11 forwarding range and below Linux's ephemeral ports. Without Slurm, the fixed ports. A port
# already taken is an error (process.VLLMServer.start), unless CAF_REUSE_VLLM=1 asks to use the
# server of this model found there.
_JOB_PORT_FIRST = 20000
_JOB_PORT_END = 32768
PORT_BLOCK = 16

#: Each role's offset in the job's block and its fixed port without Slurm.
_FIXED_PORTS: dict[str, tuple[int, int]] = {
    "llm": (11, 8100),      # the model of the pipeline's LLM steps (the judge of stage reference, ...)
}


def job_port(key: str) -> int:
    """The port of the server of role *key*: in its Slurm job's block (``$SLURM_JOB_ID``), else its
    fixed port."""
    offset, fixed = _FIXED_PORTS[key]
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdigit():
        return fixed
    blocks = (_JOB_PORT_END - _JOB_PORT_FIRST) // PORT_BLOCK
    return _JOB_PORT_FIRST + (int(job) % blocks) * PORT_BLOCK + offset


LLM_PORT = job_port("llm")


def local_api_base(port: int) -> str:
    """The OpenAI-compatible API of a server on this node at *port*."""
    return f"http://127.0.0.1:{port}/v1"


@dataclass(frozen=True)
class ServerSpec:
    """How to serve one model.

    ``model`` is the weights (a Hugging Face id or a local path) and the name the server registers
    them under. TP is fitted to the GPUs (``process.fit_tp``) from ``model_gb``, the approximate
    weight footprint, within ``allowed_tp`` (TP must divide the model's (kv-)head count); without
    ``model_gb`` it is ``tp_size`` (0: every GPU).
    """

    model: str
    port: int = LLM_PORT
    role: str = "llm"
    label: str = ""
    tp_size: int = 1
    model_gb: float | None = None
    allowed_tp: tuple[int, ...] = (1, 2, 4)
    max_model_len: int | None = 65536
    max_num_seqs: int | None = 64
    gpu_memory_utilization: float = 0.90
    enforce_eager: bool = False
    enable_prefix_caching: bool = True      # the calls of a step share its system prompt
    dtype: str | None = None
    extra_args: tuple[str, ...] = ()
    # The KV cache (GB per copy) of one request at ``max_model_len``: vLLM stops at its start with
    # less. The TP is fitted to hold it with ``overhead_gb`` (process.fitting_tp); None: only the
    # usual headroom.
    context_kv_gb: float | None = None
    # The GB per GPU a server takes beside its weights and KV cache (activations, CUDA graphs); read
    # with ``context_kv_gb`` only.
    overhead_gb: float = 2.0

    @property
    def name(self) -> str:
        """The model name a client sends."""
        return self.model

    @property
    def api_base(self) -> str:
        return local_api_base(self.port)


def _llm(model: str, label: str, extra_args: tuple[str, ...] = (), **kw) -> ServerSpec:
    """A server for the pipeline's LLM steps, tuned for throughput as DRA_Uncertainty's uq models: a
    step sends many short requests at once that share a system prompt. ``--generation-config vllm``:
    no sampling default of the model's generation_config.json is added to a request, as a hosted
    API adds none; text only (a vision tower is not loaded)."""
    return ServerSpec(model=model, label=label,
                      extra_args=("--language-model-only", "--generation-config", "vllm", *extra_args), **kw)


_SPECS: tuple[ServerSpec, ...] = (
    # The default model, with DRA_Uncertainty's settings for it (its uq model; measured there on
    # H100s, vLLM 0.34): ~30 GB of weights, 24 heads / 4 kv heads, native context 262144 (17 GB of
    # KV cache for one request of that length), 11 GB per GPU beside weights and cache with the
    # multi-token prediction head.
    _llm("Qwen/Qwen3.8-27B-FP8", "Qwen3.8-27B-FP8", max_model_len=262144, max_num_seqs=64,
         model_gb=30.0, allowed_tp=(1, 2, 4), context_kv_gb=17.0, overhead_gb=11.0,
         extra_args=("--max-num-batched-tokens", "32768",
                     "--speculative-config", '{"method": "mtp", "num_speculative_tokens": 3}')),
    # A small one for trials.
    _llm("Qwen/Qwen3.5-4B", "Qwen3.5-4B", max_model_len=65536, max_num_seqs=128, dtype="bfloat16",
         model_gb=9.0, allowed_tp=(1,), context_kv_gb=2.0),
)


def _index(specs) -> dict[str, ServerSpec]:
    index: dict[str, ServerSpec] = {}
    for spec in specs:
        if spec.name in index:
            raise ValueError(f"two vLLM server specs for {spec.name}")
        index[spec.name] = spec
    return index


SERVERS: dict[str, ServerSpec] = _index(_SPECS)


class VLLMServerError(RuntimeError):
    """A vLLM server could not be planned, started or reused."""


def bare_model_name(model: str) -> str:
    """*model* without its ``vllm/`` routing prefix."""
    return model.removeprefix("vllm/")


def server_spec(model: str) -> ServerSpec | None:
    """The registered spec of the server for *model* (``vllm/`` prefix ignored); None without one."""
    return SERVERS.get(bare_model_name(model))


def require_spec(model: str) -> ServerSpec:
    """``server_spec`` that raises when *model* has no spec."""
    spec = server_spec(model)
    if spec is None:
        raise VLLMServerError(f"no vLLM server spec for {bare_model_name(model)!r} in "
                              f"generator/vllm_server/registry.py (known: {', '.join(sorted(SERVERS))})")
    return spec


_OVERRIDES = ("port", "max_model_len", "max_num_seqs", "gpu_memory_utilization", "enable_prefix_caching")


def spec_for(model: str, opts: dict | None = None) -> ServerSpec:
    """The spec *model* is served with: its registered one, else a plain one, with the config's
    ``llm.vllm`` (*opts*) on top. A shorter ``max_model_len`` than the registered one needs less KV
    cache for one request: ``context_kv_gb`` shrinks with it."""
    opts = opts or {}
    name = bare_model_name(model)
    spec = server_spec(name)
    if spec is None:
        # Not registered: no weight size to fit a TP with, so every GPU unless the config says.
        spec = ServerSpec(model=name, label=name.rsplit("/", 1)[-1], tp_size=int(opts.get("tensor_parallel_size") or 0),
                          max_model_len=None, max_num_seqs=64)
    changes = {k: opts[k] for k in _OVERRIDES if opts.get(k) is not None}
    if opts.get("extra_args"):
        changes["extra_args"] = (*spec.extra_args, *(str(a) for a in opts["extra_args"]))
    new_len = changes.get("max_model_len")
    if new_len and spec.context_kv_gb and spec.max_model_len and new_len < spec.max_model_len:
        changes["context_kv_gb"] = round(spec.context_kv_gb * new_len / spec.max_model_len, 2)
    return dataclasses.replace(spec, **changes)
