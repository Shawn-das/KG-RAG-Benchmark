"""Index the documents of data.documents one after another (one index per document).

    python common/run_queue.py --dry-run                     # show what is done and what is pending
    python common/run_queue.py --cache-from /kaggle/input/<dataset>/cache.zip   # restore a saved cache for each new document
    python common/run_queue.py --max-hours 10                # total time budget of this session
    python common/run_queue.py --documents Novel-25646       # only these documents

Start the model servers first (common/llm_server.py, common/embed_server.py).
Finished documents (DONE.txt) are skipped, so it is safe to run again after a session ends.
When the time budget is used up, the running document stops cleanly with its cache kept;
run the same command in the next session to continue it.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.data_loader import read
from common.utils import ROOT, dataset_name, load_config

EXIT_TIME_LIMIT = 3          # same code as graphrag_pipeline/index.py


def index_folder(cfg, pipeline, doc):
    return (ROOT / cfg["paths"]["index_dir"] / pipeline / dataset_name(cfg) / f"clean__{doc}")


def is_done(cfg, pipeline, doc):
    done = index_folder(cfg, pipeline, doc) / "DONE.txt"
    return done.is_file() and done.read_text(encoding="utf-8").split() == [doc]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline", default="graphrag", choices=["graphrag", "lightrag", "hipporag2"])
    ap.add_argument("--documents", nargs="+", help="use these documents instead of data.documents")
    ap.add_argument("--max-hours", type=float, default=10.5,
                    help="time budget of this session (Kaggle stops a session at 12 hours)")
    ap.add_argument("--cache-from", help="saved cache (zip or folder) for documents without a cache")
    ap.add_argument("--stall-minutes", type=float, default=30)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true", help="only show the plan")
    args = ap.parse_args()

    cfg = load_config()
    queue = args.documents or cfg["data"]["documents"]
    sizes = {d["doc_id"]: len(d["text"]) for d in read(ROOT / cfg["data"]["corpus_file"])}
    unknown = [d for d in queue if d not in sizes]
    if unknown:
        sys.exit(f"FAILED: not in the corpus file: {unknown}")
    script = ROOT / f"{args.pipeline}_pipeline" / "index.py"
    if not script.is_file() or script.stat().st_size == 0:
        sys.exit(f"FAILED: {script.relative_to(ROOT)} is missing or empty")

    pending = [d for d in queue if not is_done(cfg, args.pipeline, d)]
    print(f"Pipeline: {args.pipeline}   Time budget: {args.max_hours} hours")
    print(f"{'document':14}{'characters':>11}   status")
    for d in queue:
        print(f"{d:14}{sizes[d]:>11,}   {'pending' if d in pending else 'done'}")
    if args.dry_run or not pending:
        print("Nothing to do." if not pending else "")
        return

    start = time.time()
    finished = []
    for doc in pending:
        left = args.max_hours - (time.time() - start) / 3600
        if left < 0.25:
            print(f"\nTime budget used up before {doc}. Run the same command in a new session.")
            break
        print(f"\n=== {doc}: {left:.1f} hours left in the budget ===", flush=True)
        cmd = [sys.executable, str(script), "--document", doc, "--max-hours", f"{left:.3f}",
               "--stall-minutes", str(args.stall_minutes), "--retries", str(args.retries)]
        if args.cache_from:
            cmd += ["--cache-from", args.cache_from]
        code = subprocess.run(cmd).returncode
        if code == EXIT_TIME_LIMIT:
            print(f"\n{doc} was stopped by the time budget (cache kept). "
                  "Run the same command in a new session to continue it.")
            break
        if code != 0 or not is_done(cfg, args.pipeline, doc):
            print(f"\nSTOPPED on {doc} (exit code {code}). Read the messages above. "
                  f"Finished in this run: {finished or 'none'}")
            sys.exit(1)
        finished.append(doc)
        print(f"=== {doc} done ===")

    still = [d for d in queue if not is_done(cfg, args.pipeline, d)]
    print(f"\nFinished in this run: {finished or 'none'}")
    print(f"Still pending: {still or 'none'}")


if __name__ == "__main__":
    main()
