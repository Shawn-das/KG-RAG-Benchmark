"""Index several documents one after another within a time budget.

    python common/run_queue.py --max-hours 10
    python common/run_queue.py --documents Novel-4128 Novel-25646 --max-hours 10

Finished indexes (DONE.txt) are skipped. An unfinished one continues from its
cache. The queue stops when the budget is used up or an index fails; run the
same command again (in a new session) to carry on.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import default_run, index_dir, load_config

MIN_HOURS = 0.05          # do not start a new index with less than 3 minutes left


def is_done(folder, document):
    done = folder / "DONE.txt"
    return done.exists() and done.read_text(encoding="utf-8").split() == [document]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--documents", nargs="+",
                        help="default: all documents in common/config.yaml")
    parser.add_argument("--pipeline", default="graphrag")
    parser.add_argument("--max-hours", type=float, required=True,
                        help="total time budget for the whole queue")
    args = parser.parse_args()

    cfg = load_config()
    documents = args.documents or cfg["data"]["documents"]
    script = ROOT / f"{args.pipeline}_pipeline" / "index.py"
    start = time.time()
    waiting = []
    for document in documents:
        folder = index_dir(cfg, args.pipeline, default_run(cfg, [document]), create=False)
        if is_done(folder, document):
            print(f"[skip] {document}: already indexed")
            continue
        left = args.max_hours - (time.time() - start) / 3600
        if left < MIN_HOURS:
            waiting.append(document)
            continue
        print(f"[run] {document}: {left:.2f} hours left in the budget")
        code = subprocess.run([sys.executable, str(script), "--document", document,
                               "--max-hours", f"{left:.3f}"]).returncode
        if code != 0:
            print(f"[stop] {document} is not finished (exit code {code}).")
            waiting = [d for d in documents if not is_done(
                index_dir(cfg, args.pipeline, default_run(cfg, [d]), create=False), d)]
            break
    if waiting:
        sys.exit("NOT FINISHED: " + ", ".join(waiting) + ". Run the same command again.")
    print("OK: all documents are indexed")


if __name__ == "__main__":
    main()
