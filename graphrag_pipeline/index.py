"""Build the GraphRAG index. One run folder (one index) per document.

Build:    python graphrag_pipeline/index.py --document Novel-4128
Continue: run the same command again (finished model calls are in the cache)
Time:     add --max-hours 9 to stop cleanly before a Kaggle session ends
Rebuild:  add --force (deletes the run folder INCLUDING its cache)

Without --document all documents in common/config.yaml go into ONE shared
index. That is not the main mode.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data_loader import load_data
from common.utils import (default_run, index_dir, load_config, require_servers,
                          results_file, save_info)

SETTINGS = ROOT / "graphrag_pipeline" / "settings.yaml"
TABLES = ("documents", "text_units", "entities", "relationships",
          "communities", "community_reports")


def check_settings(cfg):
    """Stop if settings.yaml and config.yaml disagree."""
    s = yaml.safe_load(SETTINGS.read_text(encoding="utf-8"))
    llm = s["completion_models"]["default_completion_model"]
    emb = s["embedding_models"]["default_embedding_model"]
    pairs = {
        "LLM model": (llm["model"], cfg["llm"]["model"]),
        "LLM URL": (llm["api_base"], cfg["llm"]["base_url"]),
        "temperature": (llm["call_args"]["temperature"], cfg["llm"]["temperature"]),
        "seed": (llm["call_args"]["seed"], cfg["project"]["seed"]),
        "cluster seed": (s["cluster_graph"]["seed"], cfg["project"]["seed"]),
        "concurrent requests": (s["concurrent_requests"],
                                cfg["llm"]["parallel_requests"]),
        "embedding model": (emb["model"], cfg["embedding"]["model"]),
        "embedding URL": (emb["api_base"], cfg["embedding"]["base_url"]),
        "embedding size": (s["vector_store"]["vector_size"],
                           cfg["embedding"]["dimension"]),
        "chunk size": (s["chunking"]["size"], cfg["chunking"]["size_tokens"]),
        "chunk overlap": (s["chunking"]["overlap"],
                          cfg["chunking"]["overlap_tokens"]),
    }
    wrong = [f"{name}: settings.yaml={a}, config.yaml={b}"
             for name, (a, b) in pairs.items() if a != b]
    if wrong:
        sys.exit("FAILED: settings.yaml and common/config.yaml do not match:\n  "
                 + "\n  ".join(wrong) + "\nMake them equal, then run again.")


def warn_old_answers(cfg, run):
    """After --force, answers saved for the old index would be reused."""
    base = results_file(cfg, "graphrag", run)
    old = sorted(base.parent.glob(f"{base.stem}*.jsonl"))
    if old:
        print("WARNING: these answer files belong to the OLD index. Delete them "
              "if you want new answers (query.py skips answered questions):")
        for path in old:
            print(f"  {path.relative_to(ROOT)}")


def prepare_folder(folder, documents, names):
    """Write one text file per document and copy settings.yaml."""
    old = sorted(p.name[:-4] for p in (folder / "input").glob("*.txt"))
    if old and old != names:
        sys.exit(f"FAILED: {folder.name} was started with other documents {old}. "
                 "Use another --run name, or add --force to start again.")
    shutil.rmtree(folder / "input", ignore_errors=True)
    (folder / "input").mkdir()
    for d in documents:
        (folder / "input" / f"{d['doc_id']}.txt").write_text(d["text"], encoding="utf-8")
    shutil.copy(SETTINGS, folder / "settings.yaml")


def run_graphrag(folder, max_hours):
    """Run `graphrag index`. Returns (status, seconds); status is
    ok, failed, timeout or interrupted."""
    timeout = max_hours * 3600 if max_hours else None
    start = time.perf_counter()
    try:
        result = subprocess.run(
            [sys.executable, "-m", "graphrag", "index", "--root", str(folder)],
            timeout=timeout)
        status = "ok" if result.returncode == 0 else "failed"
    except subprocess.TimeoutExpired:
        status = "timeout"
    except KeyboardInterrupt:
        status = "interrupted"
    return status, time.perf_counter() - start


def add_seconds(folder, seconds):
    """Keep the seconds of every attempt, so a resumed index has its total."""
    path = folder / "index_seconds.json"
    try:
        runs = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        runs = []
    runs.append(round(seconds, 1))
    path.write_text(json.dumps(runs), encoding="utf-8")
    return runs


def count_rows(folder):
    """Rows per output table (0 if the file is missing)."""
    counts = {}
    for table in TABLES:
        path = folder / "output" / f"{table}.parquet"
        counts[table] = len(pd.read_parquet(path)) if path.is_file() else 0
        print(f"  {table}: {counts[table]}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--document", nargs="+",
                        help="document id(s); default: all in config.yaml (one shared index)")
    parser.add_argument("--run", help="run name (default: clean__<document>)")
    parser.add_argument("--force", action="store_true",
                        help="delete the run folder, cache included, and rebuild")
    parser.add_argument("--max-hours", type=float,
                        help="stop after this many hours; run again to continue")
    args = parser.parse_args()

    cfg = load_config()
    check_settings(cfg)                                          # step 1
    documents, _ = load_data(args.document)
    names = sorted(d["doc_id"] for d in documents)
    run = args.run or default_run(cfg, names)
    folder = index_dir(cfg, "graphrag", run, create=False)

    if args.force and folder.exists():
        warn_old_answers(cfg, run)
        print(f"--force: deleting {folder} (cache included)")
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)

    done = folder / "DONE.txt"
    if done.exists():
        if done.read_text(encoding="utf-8").split() != names:
            sys.exit("FAILED: this index was built for other documents. "
                     "Use --force or another --run name.")
        print(f"Index already built: {folder}\nUse --force to rebuild it.")
        return

    require_servers(cfg)                                         # step 2
    prepare_folder(folder, documents, names)                     # step 3
    print(f"Indexing {names} into {folder}")
    status, seconds = run_graphrag(folder, args.max_hours)
    runs = add_seconds(folder, seconds)
    print(f"This attempt took {seconds / 3600:.2f} hours "
          f"({sum(runs) / 3600:.2f} hours in {len(runs)} attempt(s) in total)")

    if status == "timeout":                                      # step 4
        sys.exit(f"STOPPED: the {args.max_hours}-hour limit was reached. All finished "
                 f"model calls are saved in {folder / 'cache'}. Run the same command "
                 "again to continue. DONE.txt was NOT written.")
    if status == "interrupted":
        sys.exit(f"STOPPED by hand. The cache in {folder / 'cache'} is kept. "
                 "Run the same command again to continue.")
    if status == "failed":
        sys.exit(f"FAILED: GraphRAG stopped with an error. See {folder / 'logs'}. "
                 "Run the same command again to retry (the cache is kept).")

    print("Output tables:")                                      # step 5
    counts = count_rows(folder)
    empty = [name for name, n in counts.items() if n == 0]
    if empty:
        sys.exit(f"FAILED: empty or missing output: {empty}. See {folder / 'logs'}")
    if counts["community_reports"] < counts["communities"]:
        print("WARNING: fewer community reports than communities. Check the logs.")

    save_info(cfg, "graphrag", {                                 # step 6
        "graphrag_version": version("graphrag"),
        "documents": names,
        "index_seconds": round(sum(runs), 1),
        "index_seconds_per_attempt": runs,
        "counts": counts,
        "settings": yaml.safe_load(SETTINGS.read_text(encoding="utf-8")),
    }, run)
    (folder / "DONE.tmp").write_text("\n".join(names), encoding="utf-8")
    (folder / "DONE.tmp").replace(done)             # DONE.txt appears only when complete
    print(f"OK: GraphRAG index built in {folder}")


if __name__ == "__main__":
    main()
