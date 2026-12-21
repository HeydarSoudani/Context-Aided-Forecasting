"""A vLLM server for the length of a run: started on this node's GPUs, stopped when the run ends.

Ported from DRA_Uncertainty (src/reasoner_component/vllm_server/), cut down to one server.

vLLM is not in this project's venv: the server runs with another Python that has it (``python`` in
the config's ``llm.vllm``, else ``$CAF_VLLM_PYTHON``; the launcher points it at DRA_Uncertainty's
vLLM venv). The client side needs only the ``openai`` package.

A server that is already running is used instead when ``llm.api_base`` is set in the config:
nothing is started then.

Port: in a Slurm job one of the job's own (two jobs on a node never share one), else 8100. A port
already taken is an error. The server's log goes to ``script_logging/vllm_<jobid or pid>.log``.
"""

import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from utils.paths import REPO_ROOT

LOG_DIR = REPO_ROOT / "script_logging"


class ServerError(RuntimeError):
    pass


def default_port() -> int:
    job = os.environ.get("SLURM_JOB_ID", "")
    return 20000 + (int(job) % 800) * 16 + 11 if job.isdigit() else 8100


def visible_gpus() -> list[str]:
    ids = os.environ.get("CUDA_VISIBLE_DEVICES")
    if ids is not None:
        return [g for g in ids.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def command(python: str, model: str, port: int, tp: int, opts: dict) -> list[str]:
    cmd = [python, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--port", str(port),
           "--tensor-parallel-size", str(tp), "--trust-remote-code",
           "--gpu-memory-utilization", str(opts.get("gpu_memory_utilization", 0.9))]
    for flag, key in (("--max-model-len", "max_model_len"), ("--max-num-seqs", "max_num_seqs")):
        if opts.get(key):
            cmd += [flag, str(opts[key])]
    if opts.get("enable_prefix_caching", True):
        cmd.append("--enable-prefix-caching")
    return cmd + [str(a) for a in opts.get("extra_args") or []]


def environment(python: str, gpus: list[str]) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    # torch cu13 wheels keep NVRTC in nvidia/cu13/lib, which is not on the loader path (as DRA's _activate.sh)
    for lib in Path(python).resolve().parent.parent.glob("lib/python3*/site-packages/nvidia/cu13/lib"):
        env["LD_LIBRARY_PATH"] = f"{lib}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    return env


def wait_healthy(proc: subprocess.Popen, port: int, log: Path, timeout: float) -> None:
    url, start, interval = f"http://127.0.0.1:{port}/health", time.time(), 2.0
    while time.time() - start < timeout:
        if proc.poll() is not None:
            tail = "\n".join(log.read_text(errors="replace").splitlines()[-40:]) if log.is_file() else "(no log)"
            raise ServerError(f"the vLLM server died (exit code {proc.returncode}); end of {log}:\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=5) as reply:
                if reply.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(interval)
        interval = min(interval * 1.2, 10.0)
    raise ServerError(f"the vLLM server was not healthy after {timeout:.0f} s; see {log}")


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
        except ProcessLookupError:
            pass


@contextmanager
def serve(model: str, opts: dict, say=print) -> Iterator[str]:
    """Serve ``model`` for the ``with`` block; yields its API base (``http://127.0.0.1:<port>/v1``)."""
    python = opts.get("python") or os.environ.get("CAF_VLLM_PYTHON") or sys.executable
    port = int(opts.get("port") or default_port())
    if port_in_use(port):
        raise ServerError(f"port {port} is taken: another server is running there. Stop it, or point the run "
                          f"at it with llm.api_base: http://127.0.0.1:{port}/v1 in the config")
    gpus = visible_gpus()
    if not gpus:
        raise ServerError("backend vllm needs a GPU and none is visible: run on a GPU node "
                          "(BACKEND=vllm in the launcher), or use --backend api, or llm.api_base of a running server in the config")
    tp = int(opts.get("tensor_parallel_size") or len(gpus))
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"vllm_{os.environ.get('SLURM_JOB_ID') or os.getpid()}.log"
    cmd = command(python, model, port, tp, opts)
    say(f"starting vLLM: {model} on GPUs {','.join(gpus[:tp])} (TP {tp}), port {port}; log {log}")
    with open(log, "w") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=environment(python, gpus[:tp]),
                                start_new_session=True)   # its own process group: stop() takes its workers too
    try:
        start = time.time()
        wait_healthy(proc, port, log, float(opts.get("health_timeout", 1200)))
        say(f"vLLM ready after {time.time() - start:.0f} s")
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        stop(proc)
