"""Running a vLLM server: the process, the GPUs it gets, its cleanup.

As DRA_Uncertainty's ``reasoner_component/vllm_server/process.py``, for the one server a run of this
pipeline needs (no agent, reranker or retriever to share the GPUs with):

``plan``        the TP and the copies of a spec on this node's GPUs
``VLLMServer``  one ``vllm`` process for a ``ServerSpec``
``serve``       one server for the length of a ``with`` block

TP is fitted to the GPU memory (``fit_tp``): the smallest that holds the weights with headroom. The
server runs one copy per TP group of the GPUs (vLLM data parallel, one port, the requests spread over
the copies), so more GPUs serve more requests at once.

vLLM is not in this project's venv: the server runs with another Python that has it
(``llm.vllm.python`` of the config, else ``$CAF_VLLM_PYTHON``; the launcher points it at
DRA_Uncertainty's vLLM venv). The client side needs only the ``openai`` package.

Its log is ``script_logging/vllm_<jobid or pid>.log``. On SIGTERM (Slurm's end of a job) and at exit
every server this process started is stopped, with its whole process group.
"""

import atexit
import fcntl
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from .registry import LOG_DIR, ServerSpec, VLLMServerError

# Headroom on top of the weights for the KV cache, activations and CUDA graphs.
_TP_MEM_SAFETY = 1.2

#: Set to 1 to use a server of the model already on its port (one you started,
#: ``python -m generator.vllm_server serve``) instead of stopping at a taken port.
REUSE_ENV = "CAF_REUSE_VLLM"
PYTHON_ENV = "CAF_VLLM_PYTHON"


def vllm_python(python: str | None = None) -> str:
    """The Python that runs the server: *python*, else ``$CAF_VLLM_PYTHON``, else this one."""
    return python or os.environ.get(PYTHON_ENV) or sys.executable


# ── GPUs ────────────────────────────────────────────────────────────────────

def visible_gpus() -> list[str]:
    """The GPU ids this process may use: ``$CUDA_VISIBLE_DEVICES`` when it is set, else every GPU
    ``nvidia-smi -L`` lists (none when it fails)."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g.strip() for g in env.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    return [str(i) for i in range(sum(line.startswith("GPU ") for line in out.splitlines()))]


def per_gpu_gb() -> float | None:
    """The memory of the first visible GPU in GB, None when it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits",
                              "-i", visible_gpus()[0]], capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().split("\n")[0]) / 1024
    except Exception:  # noqa: BLE001 - no GPU, no driver, unexpected output
        return None


def _headroom(spec: ServerSpec, tp: int) -> float:
    """The GB *spec*'s server at TP *tp* needs on top of its weights: the weights times
    ``_TP_MEM_SAFETY - 1``, with ``context_kv_gb`` at least that and ``overhead_gb`` per GPU."""
    headroom = spec.model_gb * (_TP_MEM_SAFETY - 1)
    if spec.context_kv_gb is not None:
        headroom = max(headroom, spec.context_kv_gb + tp * spec.overhead_gb)
    return headroom


def _fits(spec: ServerSpec, tp: int, gpu_gb: float) -> bool:
    """Whether *tp* GPUs of *gpu_gb* hold *spec*'s weights with headroom at its
    ``gpu_memory_utilization`` (*spec* has ``model_gb``)."""
    return tp * gpu_gb * spec.gpu_memory_utilization >= spec.model_gb + _headroom(spec, tp)


def fitting_tp(spec: ServerSpec, gpu_gb: float | None, *, max_tp: int) -> int | None:
    """The smallest TP in ``spec.allowed_tp`` (at most *max_tp*) whose GPUs hold the weights with
    headroom; None when none does, or without ``spec.model_gb`` or *gpu_gb*."""
    if spec.model_gb is None or gpu_gb is None:
        return None
    return next((t for t in sorted(spec.allowed_tp) if 1 <= t <= max_tp and _fits(spec, t, gpu_gb)), None)


def fit_tp(spec: ServerSpec, gpu_gb: float | None, *, max_tp: int, say: Callable[[str], None] = print) -> int:
    """The smallest TP in ``spec.allowed_tp`` (at most *max_tp*) whose GPUs hold the weights with
    headroom. Without ``spec.model_gb`` (a model that is not registered): ``spec.tp_size``, 0 = every
    GPU. Without *gpu_gb*, the allowed TP nearest ``spec.tp_size``; when none fits, the largest
    allowed (said: it may not fit)."""
    if spec.model_gb is None:
        tp = spec.tp_size or max_tp
        say(f"[vLLM] {spec.label}: TP={tp} (not in the registry: "
            + ("llm.vllm.tensor_parallel_size)" if spec.tp_size else "every GPU)"))
        return tp
    allowed = sorted(t for t in spec.allowed_tp if t >= 1)
    capped = [t for t in allowed if t <= max_tp]
    if gpu_gb is None:
        tp = min(capped, key=lambda t: abs(t - spec.tp_size)) if capped else spec.tp_size
        say(f"[vLLM] {spec.label}: TP={tp} (GPU memory unknown)")
        return tp
    usable = gpu_gb * spec.gpu_memory_utilization
    tp = fitting_tp(spec, gpu_gb, max_tp=max_tp)
    if tp is None:
        tp = capped[-1] if capped else allowed[0]
        need = spec.model_gb + _headroom(spec, tp)
        say(f"[vLLM] {spec.label}: needs ~{need:.0f} GB, a GPU has {usable:.0f} GB usable: TP={tp} (may not fit)")
    else:
        say(f"[vLLM] {spec.label}: ~{spec.model_gb:.0f} GB weights, {usable:.0f} GB usable per GPU: TP={tp}")
    return tp


def plan(spec: ServerSpec, total_gpus: int, gpu_gb: float | None, *, tp: int | None = None, dp: int | None = None,
         say: Callable[[str], None] = print) -> tuple[int, int]:
    """(TP, copies) of *spec*'s server on *total_gpus* GPUs of *gpu_gb*: TP *tp* (default: fitted,
    ``fit_tp``) and *dp* copies (default: as many as the GPUs hold, one per TP group)."""
    if total_gpus < 1:
        raise VLLMServerError(f"{spec.label} is served by vLLM and needs a GPU; none is visible")
    if tp is not None and spec.model_gb is not None and tp not in spec.allowed_tp:
        raise VLLMServerError(f"llm.vllm.tensor_parallel_size {tp}: {spec.label} allows TP "
                              f"{', '.join(map(str, spec.allowed_tp))} (its attention heads)")
    tp = tp or fit_tp(spec, gpu_gb, max_tp=total_gpus, say=say)
    dp = dp or max(1, total_gpus // tp)
    if tp * dp > total_gpus:
        raise VLLMServerError(f"{spec.label}: TP={tp} x {dp} copies need {tp * dp} GPUs, {total_gpus} are visible. "
                              f"Ask for more or larger GPUs, or lower llm.vllm.data_parallel_size.")
    return tp, dp


# ── The server's command and environment ────────────────────────────────────

def server_command(spec: ServerSpec, tp_size: int, dp_size: int = 1, python: str | None = None) -> list[str]:
    """The command line of *spec*'s server at TP *tp_size*, *dp_size* copies (vLLM data parallel:
    one port, the requests spread over the copies)."""
    cmd = [vllm_python(python), "-m", "vllm.entrypoints.openai.api_server", "--model", spec.model,
           "--port", str(spec.port), "--tensor-parallel-size", str(tp_size),
           *(["--data-parallel-size", str(dp_size)] if dp_size > 1 else []),
           "--trust-remote-code", "--gpu-memory-utilization", str(spec.gpu_memory_utilization)]
    if spec.max_model_len is not None:
        cmd += ["--max-model-len", str(spec.max_model_len)]
    if spec.max_num_seqs is not None:
        cmd += ["--max-num-seqs", str(spec.max_num_seqs)]
    if spec.enforce_eager:
        cmd.append("--enforce-eager")
    if spec.dtype:
        cmd += ["--dtype", spec.dtype]
    if spec.enable_prefix_caching:
        cmd.append("--enable-prefix-caching")
    return cmd + list(spec.extra_args)


def server_env(gpus: Sequence[str], python: str | None = None, say: Callable[[str], None] = print) -> dict[str, str]:
    """The environment of a server on *gpus*."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    # torch cu13 wheels keep NVRTC in nvidia/cu13/lib, which is not on the loader path (as DRA's _activate.sh)
    for lib in Path(vllm_python(python)).resolve().parent.parent.glob("lib/python3*/site-packages/nvidia/cu13/lib"):
        env["LD_LIBRARY_PATH"] = f"{lib}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    # The engine needs /dev/shm for multiprocessing; containers with a few GB of it crash silently.
    try:
        shm = os.statvfs("/dev/shm")
        small_shm = shm.f_frsize * shm.f_blocks / 1024 ** 3 < 8
    except OSError:
        small_shm = False
    if small_shm:
        say("[vLLM] WARNING: /dev/shm is under 8 GB; the vLLM engine may crash (enlarge it)")
    return env


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def served_models(api_base: str) -> list[dict[str, Any]]:
    """The ``/models`` entries of the server at *api_base*; empty when nothing answers there as one."""
    try:
        with urllib.request.urlopen(f"{api_base.rstrip('/')}/models", timeout=5) as reply:
            return json.load(reply).get("data") or []
    except Exception:  # noqa: BLE001 - not a vLLM server
        return []


def reuse_allowed() -> bool:
    """Whether ``$CAF_REUSE_VLLM`` asks to use a server already running."""
    return os.environ.get(REUSE_ENV, "").strip() == "1"


# ── One server ──────────────────────────────────────────────────────────────

class VLLMServer:
    """One vLLM server process: *spec* on *gpus*, TP *tp_size* (default: their number), one copy per
    TP group of them (data parallel).

    ``start`` raises when the spec's port is taken (another job on the node, a server left running)
    or when its GPUs lack the free memory the server asks for. With ``CAF_REUSE_VLLM=1`` a server of
    the model already on the port is used instead (with a warning: its GPUs and settings are not
    this run's). ``stop`` leaves a reused server running.
    """

    def __init__(self, spec: ServerSpec, gpus: Sequence[int | str], tp_size: int | None = None, *,
                 python: str | None = None, say: Callable[[str], None] = print):
        self.spec = spec
        self.gpus = [str(g) for g in gpus]
        self.python, self.say = python, say
        self.reused = False     # a server already on the port was used, not started
        self.tp = tp_size or max(1, len(self.gpus))
        if self.gpus and len(self.gpus) % self.tp:
            raise VLLMServerError(f"{spec.label}: {len(self.gpus)} GPUs are not a multiple of TP={self.tp}")
        self.dp = max(1, len(self.gpus) // self.tp)
        self._proc: subprocess.Popen | None = None
        self._log = None
        self._lock_fd: int | None = None    # the open lock file of this server's port; None: not held
        # The process group of the server this object started (its own session: the server's PID),
        # kept after stop; None: it started none.
        self.group: int | None = None

    @property
    def api_base(self) -> str:
        return self.spec.api_base

    @property
    def log_path(self) -> Path:
        return LOG_DIR / f"vllm_{os.environ.get('SLURM_JOB_ID') or os.getpid()}.log"

    def kv_cache_tokens(self) -> int | None:
        """The KV cache of one copy in tokens, as the server logged it; None for a server this
        object did not start or a log without the line."""
        if self.group is None:
            return None
        try:
            return kv_cache_tokens_in(self.log_path.read_text(errors="replace"))
        except OSError:
            return None

    def start(self) -> None:
        self._take_port_lock()
        try:
            self._start()
        except BaseException:
            self._release_port_lock()
            raise
        if self.reused:
            self._release_port_lock()

    def _take_port_lock(self) -> None:
        """Hold a lock on this server's port (a file in the log folder) until ``stop``: a second run
        of the job starting a server on the same port stops at once, also before the first one has
        bound the port. With ``CAF_REUSE_VLLM=1`` a held lock is not an error: the port checks
        decide (``_start``)."""
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        path = LOG_DIR / f"vllm_port_{self.spec.port}.lock"
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            if reuse_allowed():
                return
            raise VLLMServerError(f"{self.spec.label}: another run on this node is starting or running a server "
                                  f"on port {self.spec.port} (lock {path} held). Wait for it to end, or stop it.")
        self._lock_fd = fd

    def _release_port_lock(self) -> None:
        fd, self._lock_fd = self._lock_fd, None
        if fd is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _start(self) -> None:
        spec = self.spec
        if port_in_use(spec.port):
            names = [m.get("id") for m in served_models(spec.api_base)]
            if not reuse_allowed() or spec.name not in names:
                raise VLLMServerError(
                    f"port {spec.port} for {spec.label} is taken by a process this run did not start "
                    f"(serving {names or 'no vLLM model'}): another job on this node, or a server left running. "
                    f"Stop it" + (f", or set {REUSE_ENV}=1 to use it" if spec.name in names else "")
                    + f", or point the run at it with llm.api_base: {spec.api_base} in the config.")
            self.say(f"[vLLM] WARNING: {spec.label} is already served on port {spec.port} by a process this run did "
                     f"not start ({REUSE_ENV}=1): using it as it is, on its own GPUs and settings, and leaving it running.")
            self.reused = True
            return
        if not self.gpus:
            raise VLLMServerError(f"{spec.label} needs at least one GPU")
        _check_free_memory(spec, self.gpus)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.say(f"[vLLM] Launching {spec.label} on GPUs {','.join(self.gpus)} (TP={self.tp} x {self.dp} "
                 f"cop{'y' if self.dp == 1 else 'ies'}, gpu_memory_utilization {spec.gpu_memory_utilization}), "
                 f"port {spec.port}; log {self.log_path}")
        self._log = open(self.log_path, "w")
        self._proc = subprocess.Popen(
            server_command(spec, self.tp, self.dp, self.python), stdout=self._log, stderr=subprocess.STDOUT,
            env=server_env(self.gpus, self.python, self.say),
            start_new_session=True,  # own process group: stop() kills vLLM's workers too
        )
        self.group = self._proc.pid
        _watch(self)

    def wait_healthy(self, timeout: float = 1200) -> None:
        """Wait for ``/health``; raises when the process dies or *timeout* passes."""
        if self.reused:
            return
        url = f"http://127.0.0.1:{self.spec.port}/health"
        start, interval = time.time(), 2.0
        while time.time() - start < timeout:
            if self._proc is not None and self._proc.poll() is not None:
                raise VLLMServerError(f"{self.spec.label} died (exit code {self._proc.returncode}); "
                                      f"end of {self.log_path}:\n{self._log_tail()}")
            try:
                with urllib.request.urlopen(url, timeout=5) as reply:
                    if reply.status == 200:
                        kv = self.kv_cache_tokens()
                        self.say(f"[vLLM] {self.spec.label} is healthy ({time.time() - start:.0f}s)"
                                 + (f", {kv:,} KV cache tokens per copy" if kv else ""))
                        return
            except (urllib.error.URLError, ConnectionError, OSError):
                pass
            time.sleep(interval)
            interval = min(interval * 1.2, 10.0)
        self.stop()
        raise VLLMServerError(f"{self.spec.label} not healthy after {timeout:.0f}s; see {self.log_path}")

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            self.say(f"[vLLM] Stopping {self.spec.label} (PID {proc.pid})")
            _kill_group(proc, signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                _kill_group(proc, signal.SIGKILL)
                proc.wait(timeout=10)
        if proc is not None and self.group is not None:
            # Also when the API process was already gone (a failed start): its engine and workers,
            # in its group, can outlive it and keep the GPUs.
            _kill_group_id(self.group)
        if self._log is not None:
            self._log.close()
            self._log = None
        self._release_port_lock()
        _STARTED.discard(self)

    def _log_tail(self, lines: int = 60) -> str:
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-lines:])
        except OSError:
            return "(no log)"


_KV_TOKENS_LINE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")


def kv_cache_tokens_in(log_text: str) -> int | None:
    """The KV cache of one copy in tokens from a vLLM server's log: its ``GPU KV cache size:
    906,560 tokens`` line (one per data-parallel engine: the smallest); None without one."""
    found = [int(m.group(1).replace(",", "")) for m in _KV_TOKENS_LINE.finditer(log_text)]
    return min(found) if found else None


# ── Cleanup ─────────────────────────────────────────────────────────────────

def _kill_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), sig)
    except (ProcessLookupError, OSError):
        proc.send_signal(sig)


def _kill_group_id(group: int) -> None:
    """SIGKILL what is left of the process group *group* of a server this process started (its own
    session): a vLLM server's engine and workers are in its group and hold the GPU memory, and can
    outlive the API process. This process's own group is never *group* (start_new_session)."""
    if group == os.getpgrp():
        return
    try:
        os.killpg(group, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


#: The servers this process started and has not stopped: stopped at exit and on SIGTERM.
_STARTED: set[VLLMServer] = set()
_HOOK_LOCK = threading.Lock()
_HOOKED = False


def stop_all() -> None:
    for server in list(_STARTED):
        try:
            server.stop()
        except Exception as exc:  # noqa: BLE001 - stop the others too
            print(f"[vLLM] stopping {server.spec.label} failed: {exc}", file=sys.stderr)


def _watch(server: VLLMServer) -> None:
    """Have the exit of this process and SIGTERM (Slurm's end of a job: little time left) stop
    *server*. One handler for the process, installed with the first server from the main thread; a
    handler set before it (not ours) is called after the servers stop, else the process exits with
    128 + the signal."""
    global _HOOKED
    with _HOOK_LOCK:
        _STARTED.add(server)
        if _HOOKED:
            return
        _HOOKED = True
        atexit.register(stop_all)
        if threading.current_thread() is not threading.main_thread():
            return
        previous = signal.getsignal(signal.SIGTERM)

        def on_sigterm(signum, frame):
            stop_all()
            if callable(previous):
                previous(signum, frame)
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, on_sigterm)


# ── GPU memory ──────────────────────────────────────────────────────────────

def gpu_memory(ids: Sequence[str]) -> list[tuple[int, int]]:
    """(free, total) MB of each GPU of *ids*."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits",
                          "-i", ",".join(map(str, ids))], capture_output=True, text=True, timeout=10).stdout
    return [tuple(int(x) for x in line.split(",")) for line in out.strip().split("\n")]


def _gpu_holders(ids: Sequence[str]) -> str:
    """The processes using the GPUs *ids*, as ``PID name (MB)`` text."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader,nounits", "-i", ",".join(map(str, ids))],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:  # noqa: BLE001 - no nvidia-smi
        return "unknown"
    rows = [[x.strip() for x in line.split(",")] for line in out.strip().split("\n") if line.strip()]
    return "; ".join(f"PID {pid} {name} ({mb} MB)" for pid, name, mb in rows) or "none listed"


def _check_free_memory(spec: ServerSpec, gpus: Sequence[str]) -> None:
    """Raise when a GPU of *gpus* has less free memory than *spec* asks for
    (``gpu_memory_utilization`` of its total): vLLM would fail later with a less clear error.
    Skipped when nvidia-smi cannot be read."""
    try:
        usage = gpu_memory(gpus)
    except Exception:  # noqa: BLE001 - no nvidia-smi: let vLLM check
        return
    short = [(gpu, free, total) for gpu, (free, total) in zip(gpus, usage) if free < spec.gpu_memory_utilization * total]
    if short:
        detail = ", ".join(f"GPU {gpu} {free} MB free of {total} MB" for gpu, free, total in short)
        raise VLLMServerError(
            f"{spec.label} asks for {spec.gpu_memory_utilization:.0%} of each GPU but {detail}; held by: "
            f"{_gpu_holders([g for g, _, _ in short])}. Stop those processes (a vLLM server left by an earlier "
            f"run?) and run again.")


# ── One server for a block ──────────────────────────────────────────────────

@contextmanager
def serve(spec: ServerSpec, *, tp: int | None = None, dp: int | None = None, python: str | None = None,
          health_timeout: float = 1200, say: Callable[[str], None] = print) -> Iterator[VLLMServer]:
    """Serve *spec* for the ``with`` block and yield its server (``api_base``, ``dp``,
    ``kv_cache_tokens()``, ``reused``).

    It starts on the visible GPUs (``plan``: TP fitted to them, one copy per TP group) and stops when
    the block ends, also on an error. A taken port stops it, unless ``CAF_REUSE_VLLM=1`` asks to use
    the server of the model found there (left running)."""
    gpus: list[str] = []
    if not (port_in_use(spec.port) and reuse_allowed()):
        visible = visible_gpus()
        if not visible:
            raise VLLMServerError(f"{spec.label} is served by vLLM and needs a GPU, and none is visible: run on a GPU "
                                  f"node (BACKEND=vllm in the launcher), or use --llm-backend api, or llm.api_base of a "
                                  f"running server in the config")
        tp, dp = plan(spec, len(visible), per_gpu_gb(), tp=tp, dp=dp, say=say)
        gpus = visible[:tp * dp]
    server = VLLMServer(spec, gpus, tp_size=tp, python=python, say=say)
    try:
        server.start()
        server.wait_healthy(health_timeout)
        yield server
    finally:
        server.stop()
