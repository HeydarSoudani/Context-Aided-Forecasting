"""CLI: run a vLLM server in the foreground.

    python -m generator.vllm_server list
    python -m generator.vllm_server serve <model> [--port N] [--tp N] [--dp N]
        [--max-model-len N] [--max-num-seqs N] [--dry-run] [any vllm flag ...]

<model> is a registered name (``list``) or any Hugging Face id (served with plain settings). The
server runs with ``$CAF_VLLM_PYTHON``. A run of the pipeline uses it with ``llm.api_base`` of the
config, or with ``CAF_REUSE_VLLM=1`` when it is on the run's own port.
"""

import argparse
import os
import shlex

from .process import per_gpu_gb, plan, server_command, server_env, visible_gpus
from .registry import SERVERS, VLLMServerError, spec_for

_TP_FLAGS = ("--tensor-parallel-size", "-tp", "--data-parallel-size", "-dp")


def main(argv: list[str] | None = None) -> None:
    # No abbreviations: a vllm flag passed through must not be taken for a prefix of one of ours.
    parser = argparse.ArgumentParser(prog="python -m generator.vllm_server", allow_abbrev=False,
                                     description="Serve a vLLM model in the foreground.")
    commands = parser.add_subparsers(dest="command", required=True)
    serve_cmd = commands.add_parser("serve", allow_abbrev=False, help="run the server of MODEL (unknown flags go to vllm)")
    serve_cmd.add_argument("model", help="a registered model name (see `list`) or a Hugging Face id")
    serve_cmd.add_argument("--port", type=int)
    serve_cmd.add_argument("--tp", type=int, help="tensor parallel size (default: fitted to the GPUs)")
    serve_cmd.add_argument("--dp", type=int, help="copies (default: one per TP group of the visible GPUs)")
    serve_cmd.add_argument("--max-model-len", type=int)
    serve_cmd.add_argument("--max-num-seqs", type=int)
    serve_cmd.add_argument("--dry-run", action="store_true", help="print the command instead of running it")
    commands.add_parser("list", help="the registered servers")
    args, extra = parser.parse_known_args(argv)

    if args.command == "list":
        if extra:
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
        for name, spec in sorted(SERVERS.items()):
            print(f"{spec.role:<6} {spec.port:<6} {name}")
        return

    # TP and the copies decide the GPUs the server gets, so they are set with --tp and --dp only.
    if any(a in _TP_FLAGS or a.split("=", 1)[0] in _TP_FLAGS for a in extra):
        parser.error("set the tensor parallel size and the copies with --tp and --dp (they also pick the GPUs)")
    spec = spec_for(args.model, {"port": args.port, "max_model_len": args.max_model_len,
                                 "max_num_seqs": args.max_num_seqs, "extra_args": extra})
    visible = visible_gpus()
    try:
        if visible:
            tp, dp = plan(spec, len(visible), per_gpu_gb(), tp=args.tp, dp=args.dp)
        else:   # no GPU here: only a dry run makes sense
            tp, dp = args.tp or spec.tp_size or 1, args.dp or 1
    except VLLMServerError as e:
        parser.error(str(e))
    gpus = visible[:tp * dp] if visible else [str(i) for i in range(tp * dp)]
    cmd = server_command(spec, tp, dp)
    print(f"[vLLM] {spec.label}: model {spec.name}, port {spec.port}, TP {tp} x {dp}, GPUs {','.join(gpus)}")
    if args.dry_run or not visible:
        print(f"CUDA_VISIBLE_DEVICES={','.join(gpus)} {shlex.join(cmd)}")
        if not args.dry_run:
            parser.error("no GPU is visible: printed the command only")
        return
    os.execve(cmd[0], cmd, server_env(gpus))


if __name__ == "__main__":
    main()
