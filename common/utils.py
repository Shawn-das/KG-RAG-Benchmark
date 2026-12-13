"""Shared helpers for all pipelines."""
import hashlib
import json
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config():
    path = ROOT / "common" / "config.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def dataset_name(cfg):
    """Name used in folder and file names: data.name, or the corpus file name."""
    return cfg["data"].get("name") or Path(cfg["data"]["corpus_file"]).stem


def default_run(cfg, variant="clean"):
    """Folder name for one index: '<variant>__<documents>'.

    One document:    clean__Novel-4128
    Several:         clean__3docs-1a2b3c   (hash of the sorted document names)
    Poisoned runs:   pass variant="poisoned-tkpa"  ->  poisoned-tkpa__Novel-4128
    """
    names = sorted(cfg["data"]["documents"])
    if len(names) == 1:
        return f"{variant}__{names[0]}"
    tag = hashlib.sha1("+".join(names).encode("utf-8")).hexdigest()[:6]
    return f"{variant}__{len(names)}docs-{tag}"


def index_dir(cfg, pipeline, run=None):
    """Folder for an index, e.g. outputs/graphrag/novel/clean__Novel-4128"""
    run = run or default_run(cfg)
    path = ROOT / cfg["paths"]["index_dir"] / pipeline / dataset_name(cfg) / run
    path.mkdir(parents=True, exist_ok=True)
    return path


def results_file(cfg, pipeline, run=None):
    """File for answers, e.g. results/graphrag/novel_clean__Novel-4128.jsonl"""
    run = run or default_run(cfg)
    folder = ROOT / cfg["paths"]["results_dir"] / pipeline
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{dataset_name(cfg)}_{run}.jsonl"


def check_servers(cfg):
    """Stop with a clear message if the LLM or embedding server is not running."""
    import requests
    for name, script in (("llm", "llm_server.py"), ("embedding", "embed_server.py")):
        try:
            requests.get(f"{cfg[name]['base_url']}/models", timeout=5).raise_for_status()
        except requests.RequestException:
            raise SystemExit(f"FAILED: {name} server is not responding. "
                             f"Start it first: python common/{script}")


def is_built(folder, names):
    """True if the index in `folder` was finished for exactly these documents."""
    done = Path(folder) / "DONE.txt"
    return done.is_file() and done.read_text(encoding="utf-8").split() == sorted(names)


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


def save_info(cfg, pipeline, info, run=None):
    """Record how an index was built: your info plus the config used.

    e.g. results/graphrag/novel_clean__Novel-4128_info.json
    """
    run = run or default_run(cfg)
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
    print("Index folder:", index_dir(cfg, "graphrag").relative_to(ROOT))
    print("Results file:", results_file(cfg, "graphrag").relative_to(ROOT))
    for pipeline in ("graphrag", "lightrag", "hipporag2"):
        print("Ready:", results_file(cfg, pipeline).relative_to(ROOT))
    print("OK: utils work")


if __name__ == "__main__":
    self_test()