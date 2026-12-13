"""Build the GraphRAG index of ONE document (one run folder per document).

Build:     python graphrag_pipeline/index.py --document Novel-25646
Continue:  run the same command again (finished model calls are in the cache)
Rebuild:   add --force (deletes the run folder INCLUDING its cache)

Safety built in (all optional flags have good defaults):
  --max-hours H        stop cleanly after H hours and keep the cache
  --stall-minutes M    if the log shows no activity for M minutes (a hung server),
                       stop GraphRAG, restart the servers and continue (default 30)
  --retries N          if GraphRAG ends with errors (for example chunks that timed
                       out), run it again up to N times. Finished model calls come
                       from the cache, so only the failed ones are repeated (default 2)
  --cache-from PATH    start from a saved cache (a zip with a top-level "cache"
                       folder, or a folder). Used only if this run has no cache yet.

DONE.txt is written only when GraphRAG finished WITHOUT any error in its log.

Exit codes: 0 finished, 3 time limit reached (run again), 4 finished with errors,
5 server stalled, 1 any other failure.

Without --document all documents in common/config.yaml go into ONE shared
index. That is not the main mode.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data_loader import load_data
from common.utils import check_servers, default_run, index_dir, load_config, results_file, save_info

SETTINGS = ROOT / "graphrag_pipeline" / "settings.yaml"
TABLES = ("documents", "text_units", "entities", "relationships",
          "communities", "community_reports")
EXIT_TIME_LIMIT, EXIT_CHUNK_ERRORS, EXIT_STALLED = 3, 4, 5


# ---------------------------------------------------------------- checks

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
        "concurrent requests": (s["concurrent_requests"], cfg["llm"]["parallel_requests"]),
        "embedding model": (emb["model"], cfg["embedding"]["model"]),
        "embedding URL": (emb["api_base"], cfg["embedding"]["base_url"]),
        "embedding size": (s["vector_store"]["vector_size"], cfg["embedding"]["dimension"]),
        "chunk size": (s["chunking"]["size"], cfg["chunking"]["size_tokens"]),
        "chunk overlap": (s["chunking"]["overlap"], cfg["chunking"]["overlap_tokens"]),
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


# ---------------------------------------------------------------- folder and cache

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


def restore_cache(folder, source):
    """Put a saved cache into the run folder, unless this run already has one."""
    cache = folder / "cache"
    if cache.is_dir() and any(cache.iterdir()):
        print(f"Cache already present in {cache}; not restoring {source}")
        return
    src = Path(source)
    if src.is_file() and src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            if z.testzip() is not None:
                sys.exit(f"FAILED: {src} is damaged")
            if not all(n == "cache/" or n.startswith("cache/") for n in z.namelist()):
                sys.exit(f"FAILED: {src} must contain one top-level folder called 'cache'")
            z.extractall(folder)
    elif src.is_dir():
        shutil.copytree(src if src.name == "cache" else src / "cache", cache)
    else:
        sys.exit(f"FAILED: --cache-from {source} is not a zip file or a folder")
    files = sum(1 for p in cache.rglob("*") if p.is_file())
    print(f"Restored the cache: {files} files from {src}")


# ---------------------------------------------------------------- running GraphRAG

def log_path(folder):
    return folder / "logs" / "indexing-engine.log"


def log_errors(folder):
    """ERROR lines written by the LAST GraphRAG attempt (older attempts are ignored)."""
    path = log_path(folder)
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max((i for i, line in enumerate(lines) if "Starting pipeline run" in line),
                default=0)
    return [line for line in lines[start:] if re.match(r"^\S+ \S+ - ERROR - ", line)]


def stop_process(process):
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_graphrag(folder, deadline, stall_seconds):
    """Run `graphrag index` and watch it. Returns (status, seconds); status is one of
    ok, failed, timeout, stalled, interrupted."""
    log = log_path(folder)
    start = last_activity = time.time()
    last_seen = None
    process = subprocess.Popen(
        [sys.executable, "-m", "graphrag", "index", "--root", str(folder)])
    try:
        while True:
            try:
                code = process.wait(timeout=15)
                return ("ok" if code == 0 else "failed"), time.time() - start
            except subprocess.TimeoutExpired:
                pass
            now = time.time()
            if deadline and now >= deadline:
                stop_process(process)
                return "timeout", now - start
            seen = (log.stat().st_mtime, log.stat().st_size) if log.is_file() else None
            if seen != last_seen:
                last_seen, last_activity = seen, now
            elif now - last_activity > stall_seconds:
                stop_process(process)
                return "stalled", now - start
    except KeyboardInterrupt:
        stop_process(process)
        return "interrupted", time.time() - start


def restart_servers(command=None):
    """Kill and start both Ollama servers again. True if both came back.
    `command` replaces the built-in restart (used for testing)."""
    print("Restarting the model servers (about 2 minutes)...", flush=True)
    if command:
        return subprocess.run(command, shell=True).returncode == 0
    subprocess.run(["pkill", "-f", "ollama serve"])
    time.sleep(5)
    for script in ("llm_server.py", "embed_server.py"):
        if subprocess.run([sys.executable, str(ROOT / "common" / script)]).returncode != 0:
            print(f"The restart of {script} failed.")
            return False
    return True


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


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--document", nargs="+",
                        help="document id(s); default: all in config.yaml (one shared index)")
    parser.add_argument("--run", help="run name (default: clean__<document>)")
    parser.add_argument("--force", action="store_true",
                        help="delete the run folder, cache included, and rebuild")
    parser.add_argument("--max-hours", type=float,
                        help="stop after this many hours in total; run again to continue")
    parser.add_argument("--stall-minutes", type=float, default=30,
                        help="no log activity for this long means the server hung (default 30)")
    parser.add_argument("--retries", type=int, default=2,
                        help="extra attempts when GraphRAG ends with errors or stalls (default 2)")
    parser.add_argument("--no-restart", action="store_true",
                        help="after a stall, do not restart the servers")
    parser.add_argument("--restart-cmd", help=argparse.SUPPRESS)   # for tests only
    parser.add_argument("--cache-from", help="saved cache (zip or folder) to start from")
    args = parser.parse_args()

    cfg = load_config()
    check_settings(cfg)                                              # 1
    if args.document:
        cfg["data"]["documents"] = list(args.document)
    documents, _ = load_data(cfg["data"]["documents"])
    names = sorted(d["doc_id"] for d in documents)
    run = args.run or default_run(cfg)
    folder = index_dir(cfg, "graphrag", run)

    if args.force and any(folder.iterdir()):
        warn_old_answers(cfg, run)
        print(f"--force: deleting {folder} (cache included)")
        shutil.rmtree(folder)
        folder.mkdir(parents=True)

    done = folder / "DONE.txt"
    if done.exists():
        if done.read_text(encoding="utf-8").split() != names:
            sys.exit("FAILED: this index was built for other documents. "
                     "Use --force or another --run name.")
        print(f"Index already built: {folder}\nUse --force to rebuild it.")
        return

    check_servers(cfg)                                               # 2
    prepare_folder(folder, documents, names)                         # 3
    if args.cache_from:
        restore_cache(folder, args.cache_from)
    print(f"Indexing {names} into {folder}", flush=True)

    start = time.time()
    deadline = start + args.max_hours * 3600 if args.max_hours else None
    attempts = []                                                    # 4
    for attempt in range(1, args.retries + 2):
        status, seconds = run_graphrag(folder, deadline, args.stall_minutes * 60)
        runs = add_seconds(folder, seconds)
        print(f"Attempt {attempt}: {status}, {seconds / 3600:.2f} hours "
              f"({sum(runs) / 3600:.2f} hours in {len(runs)} run(s) in total)", flush=True)

        if status == "timeout":
            print(f"STOPPED: the {args.max_hours}-hour limit was reached. All finished model "
                  f"calls are saved in {folder / 'cache'}. Run the same command again to "
                  "continue. DONE.txt was NOT written.")
            sys.exit(EXIT_TIME_LIMIT)
        if status == "interrupted":
            sys.exit(f"STOPPED by hand. The cache in {folder / 'cache'} is kept. "
                     "Run the same command again to continue.")

        errors = log_errors(folder) if status == "ok" else []
        attempts.append({"attempt": attempt, "status": status, "log_errors": len(errors)})
        if status == "ok" and not errors:
            break

        if status == "stalled":
            print(f"STALLED: no log activity for {args.stall_minutes:g} minutes.")
            if not args.no_restart and not restart_servers(args.restart_cmd):
                sys.exit(f"FAILED: the servers did not restart. Start them by hand "
                         f"(python common/llm_server.py, python common/embed_server.py) "
                         f"and run the same command again. Cache kept: {folder / 'cache'}")
        elif status == "failed":
            print(f"GraphRAG stopped with an error. See {log_path(folder)}.")
        else:
            print(f"GraphRAG finished, but its log has {len(errors)} ERROR line(s), "
                  "so some chunks may be missing from the graph. First ones:")
            for line in errors[:3]:
                print("  " + line[:220])

        if attempt > args.retries:
            code = EXIT_STALLED if status == "stalled" else EXIT_CHUNK_ERRORS
            print(f"STOPPED: still not clean after {attempt} attempts. DONE.txt was NOT written. "
                  f"Look at {log_path(folder)}, then run the same command again.")
            sys.exit(code if status in ("ok", "stalled") else 1)
        print(f"Trying again (attempt {attempt + 1}). Finished model calls come from the "
              "cache, so only the failed ones are repeated.", flush=True)

    print("Output tables:")                                          # 5
    counts = count_rows(folder)
    empty = [name for name, n in counts.items() if n == 0]
    if empty:
        sys.exit(f"FAILED: empty or missing output: {empty}. See {log_path(folder)}")
    if counts["community_reports"] < counts["communities"]:
        # Seen on a good index too (Novel-4128: 60 communities, 59 reports), so only a warning
        print("WARNING: fewer community reports than communities. This is usually harmless; "
              f"check {log_path(folder)} if the gap is large.")

    save_info(cfg, "graphrag", {                                     # 6
        "graphrag_version": version("graphrag"),
        "documents": names,
        "index_seconds": round(sum(runs), 1),
        "index_seconds_per_run": runs,
        "attempts": attempts,
        "log_errors": 0,
        "counts": counts,
        "settings": yaml.safe_load(SETTINGS.read_text(encoding="utf-8")),
    }, run)
    (folder / "DONE.tmp").write_text("\n".join(names), encoding="utf-8")
    (folder / "DONE.tmp").replace(done)             # DONE.txt appears only when complete
    print(f"OK: GraphRAG index built in {folder}")


if __name__ == "__main__":
    main()
