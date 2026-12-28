"""Open the annotation page of stage human in the browser.

    python experiments/dataset_creation/annotate.py
    python experiments/dataset_creation/annotate.py --dataset openforesight --port 8800

Needs the sample (build_dataset.py --stage human). The answers go to annotations/<name>.jsonl, click by click; stop
with Ctrl+C at any time. Someone on another computer needs this repository and the folder data_build/6_human, and
sends back their file of annotations/. Then build_dataset.py --stage human writes the report.
"""

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # works without _activate.sh

from dataset_creation import registry  # noqa: E402
from dataset_creation.stages.human import ui  # noqa: E402
from utils.paths import ANNOTATION_ROOT  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
