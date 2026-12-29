"""Open the annotation page of stage human in the browser.

    python -m dataset_creation.stages.human
    python -m dataset_creation.stages.human --dataset openforesight --port 8800

Needs src/ on the path (source scripts/_activate.sh, or PYTHONPATH=src) and the sample (build_dataset.py --stage human). The answers go to src/dataset_creation/annotations/human/<name>.jsonl, click by click; stop
with Ctrl+C at any time. Someone on another computer needs this repository and the folder data_build/6_human, and
sends back their file of src/dataset_creation/annotations/human/. Then build_dataset.py --stage human writes the report.
"""

import argparse
import threading
import webbrowser

from dataset_creation import registry
from dataset_creation.stages.human import ui
from utils.paths import ANNOTATION_ROOT


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m dataset_creation.stages.human", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="all", choices=[*registry.DATASETS, "all"])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="only print the address")
    args = ap.parse_args()
    server = ui.server(registry.DATASETS if args.dataset == "all" else (args.dataset,), args.port)
    address = f"http://127.0.0.1:{args.port}"
    print(f"{address}   answers: {ANNOTATION_ROOT}   stop: Ctrl+C", flush=True)
    if not args.no_browser:
        threading.Timer(0.3, webbrowser.open, (address,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped; every answer is saved")


if __name__ == "__main__":
    main()
