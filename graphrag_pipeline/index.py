"""Build the GraphRAG index for the documents chosen in config.yaml.

Run:      python graphrag_pipeline/index.py
Rebuild:  python graphrag_pipeline/index.py --force   (deletes the old index)
"""
import argparse
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data_loader import load_data
from common.utils import index_dir, load_config, save_info, timer

SETTINGS = ROOT / "graphrag_pipeline" / "settings.yaml"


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
        sys.exit("FAILED: settings do not match\n  " + "\n  ".join(wrong))


def check_servers(cfg):
    for name in ("llm", "embedding"):
        try:
            requests.get(f"{cfg[name]['base_url']}/models", timeout=5).raise_for_status()
        except requests.RequestException:
            sys.exit(f"FAILED: {name} server is not responding. "
                     f"Run python common/{'llm' if name == 'llm' else 'embed'}_server.py")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="clean", help="name of this experiment run")
    parser.add_argument("--force", action="store_true", help="delete and rebuild")
    args = parser.parse_args()

    cfg = load_config()
    check_settings(cfg)
    documents, _ = load_data()
    names = sorted(d["doc_id"] for d in documents)

    folder = index_dir(cfg, "graphrag", args.run)
    if args.force:
        shutil.rmtree(folder)
        folder.mkdir(parents=True)
    done = folder / "DONE.txt"
    if done.exists():
        if done.read_text(encoding="utf-8").split() != names:
            sys.exit("FAILED: this index has different documents. Use --force.")
        print(f"Index already built: {folder}\nUse --force to rebuild it.")
        return
    check_servers(cfg)

    # Prepare the run folder: settings plus one text file per document
    shutil.rmtree(folder / "input", ignore_errors=True)
    (folder / "input").mkdir()
    for d in documents:
        (folder / "input" / f"{d['doc_id']}.txt").write_text(d["text"], encoding="utf-8")
    shutil.copy(SETTINGS, folder / "settings.yaml")

    print(f"Indexing {len(documents)} document(s) into {folder}")
    with timer("indexing") as t:
        result = subprocess.run(
            [sys.executable, "-m", "graphrag", "index", "--root", str(folder)])
    if result.returncode != 0:
        sys.exit(f"FAILED: GraphRAG stopped. See the logs in {folder / 'logs'}")

    # Check that the graph is not empty
    counts = {}
    for table in ("documents", "text_units", "entities", "relationships",
                  "communities", "community_reports"):
        path = folder / "output" / f"{table}.parquet"
        counts[table] = len(pd.read_parquet(path)) if path.is_file() else 0
        print(f"  {table}: {counts[table]}")
    empty = [name for name, n in counts.items() if n == 0]
    if empty:
        sys.exit(f"FAILED: empty output: {empty}. See the logs in {folder / 'logs'}")
    if counts["community_reports"] < counts["communities"]:
        print("WARNING: some communities have no report. Check the logs.")

    save_info(cfg, "graphrag", {
        "graphrag_version": version("graphrag"),
        "documents": names,
        "index_seconds": round(t["seconds"], 1),
        "counts": counts,
        "settings": yaml.safe_load(SETTINGS.read_text(encoding="utf-8")),
    }, args.run)
    done.write_text("\n".join(names), encoding="utf-8")
    print("OK: GraphRAG index built")


if __name__ == "__main__":
    main()