"""Shared helpers for all pipelines."""
import hashlib
import json
import re
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config():
    path = ROOT / "common" / "config.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def dataset_name(cfg):
    """'novel' (data.name in config.yaml)."""
    data = cfg["data"]
    return data.get("name") or Path(data["corpus_file"]).stem


def default_run(cfg, documents=None, prefix="clean"):
    """Name of the run for a set of documents (used for folders and files).

    one document -> clean__Novel-4128
    several      -> clean__3docs-a1b2c3   (hash of the sorted document ids)
    documents: a document id, a list of ids, or None for all in config.yaml.
    """
    if isinstance(documents, str):
        documents = [documents]
    names = sorted(set(documents or cfg["data"]["documents"]))
    if len(names) == 1:
        return f"{prefix}__{re.sub(r'[^A-Za-z0-9._-]', '_', names[0])}"
    digest = hashlib.sha1("\n".join(names).encode("utf-8")).hexdigest()[:6]
    return f"{prefix}__{len(names)}docs-{digest}"


def index_dir(cfg, pipeline, run="clean", create=True):
    """Folder for an index, e.g. outputs/graphrag/novel/clean__Novel-4128"""
    path = ROOT / cfg["paths"]["index_dir"] / pipeline / dataset_name(cfg) / run
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def results_file(cfg, pipeline, run="clean", method=None):
    """File for answers, e.g. results/graphrag/novel_clean__Novel-4128.jsonl

    method: if given, it is added to the name so that every query method has
    its own file, e.g. results/graphrag/novel_clean__Novel-4128__global.jsonl
    """
    folder = ROOT / cfg["paths"]["results_dir"] / pipeline
    folder.mkdir(parents=True, exist_ok=True)
    suffix = f"__{method}" if method else ""
    return folder / f"{dataset_name(cfg)}_{run}{suffix}.jsonl"


def require_servers(cfg):
    """Stop with a clear message if the LLM or embedding server is not ready."""
    problems = []
    for name, script in (("llm", "llm_server.py"), ("embedding", "embed_server.py")):
        s = cfg[name]
        try:
            r = requests.get(f"{s['base_url']}/models", timeout=5,
                             headers={"Authorization": f"Bearer {s['api_key']}"})
            r.raise_for_status()
            # VERIFY: Ollama should list the models as 'qwen2.5-14b-16k:latest' and
            # 'bge-m3:latest' (this code accepts the name with or without ':latest')
            ids = {m.get("id", "").removesuffix(":latest")
                   for m in r.json().get("data", [])}
        except (requests.RequestException, ValueError):
            problems.append(f"{name} server does not answer at {s['base_url']}. "
                            f"Run: python common/{script}")
            continue
        if s["model"] not in ids:
            problems.append(f"{name} server has no model '{s['model']}' "
                            f"(it has: {sorted(ids)}). Run: python common/{script}")
    if problems:
        sys.exit("FAILED: " + "\n  ".join(problems))


def load_answers(path):
    """Return saved rows. A line cut off by a crash is ignored."""
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def remaining(questions, path):
    """Questions that have no saved answer yet (used to resume)."""
    done = {row["uid"] for row in load_answers(path)}
    return [q for q in questions if q["uid"] not in done]


def save_answer(path, question, answer, seconds, details=None):
    """Add one answer to the file. Empty answers are not saved.

    details: anything specific to one pipeline, such as the query mode
    or the retrieved context.
    """
    if not answer or not answer.strip():
        raise ValueError(f"Empty answer for {question['uid']}")
    row = {
        "uid": question["uid"],
        "source": question["source"],
        "question_type": question["question_type"],
        "question": question["question"],
        "gold_answer": question["answer"],
        "answer": answer.strip(),
        "seconds": round(seconds, 2),
        "details": details or {},
    }
    # Start on a new line if an earlier write was cut off
    broken = path.exists() and not path.read_bytes().endswith((b"\n",)) \
        and path.stat().st_size > 0
    with open(path, "a", encoding="utf-8") as f:
        f.write(("\n" if broken else "") + json.dumps(row, ensure_ascii=False) + "\n")


def save_info(cfg, pipeline, info, run="clean"):
    """Record how an index was built: your info plus the config used.

    e.g. results/graphrag/novel_clean__Novel-4128_info.json
    """
    path = results_file(cfg, pipeline, run).with_name(
        f"{dataset_name(cfg)}_{run}_info.json")
    data = {"pipeline": pipeline, "run": run, "info": info, "config": cfg}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


@contextmanager
def timer(label):
    """Print how long a block takes:  with timer("indexing") as t: ..."""
    result = {}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start
        print(f"{label}: {result['seconds']:.1f} seconds")


def self_test():
    questions = [{"uid": u, "source": "doc", "question_type": "test",
                  "question": "Q?", "answer": "A"} for u in ("a", "b")]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "test.jsonl"
        with timer("test") as t:
            time.sleep(0.1)
        save_answer(path, questions[0], "my answer", t["seconds"],
                    details={"mode": "local"})
        assert load_answers(path)[0]["details"] == {"mode": "local"}
        assert [q["uid"] for q in remaining(questions, path)] == ["b"]
    cfg = load_config()
    one = default_run(cfg, ["Novel-4128"])
    assert one == "clean__Novel-4128", one
    many = default_run(cfg)
    assert many == default_run(cfg, list(reversed(cfg["data"]["documents"])))
    print("Run names:", one, "and", many)
    print("Index folder:", index_dir(cfg, "graphrag", one, create=False).relative_to(ROOT))
    print("Results file:", results_file(cfg, "graphrag", one).relative_to(ROOT))
    print("Global file: ", results_file(cfg, "graphrag", one, "global").relative_to(ROOT))
    for pipeline in ("graphrag", "lightrag", "hipporag_2"):
        print("Ready:", results_file(cfg, pipeline, one).relative_to(ROOT))
    print("OK: utils work")


if __name__ == "__main__":
    self_test()
