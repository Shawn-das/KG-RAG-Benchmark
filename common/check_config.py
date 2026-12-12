"""Check that common/config.yaml is complete and consistent.

Run from the project root:  python common/check_config.py
"""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "common" / "config.yaml"

REQUIRED = {
    "project": ["name", "seed"],
    "llm": ["base_model", "model", "host", "port", "base_url", "api_key", "gpu",
            "context_size", "temperature", "parallel_requests",
            "flash_attention", "kv_cache_type"],
    "embedding": ["model", "host", "port", "base_url", "api_key", "gpu",
                  "dimension", "parallel_requests"],
    "chunking": ["size_tokens", "overlap_tokens"],
    "data": ["name", "corpus_file", "questions_file", "documents",
             "question_limit"],
    "paths": ["results_dir", "index_dir"],
    "versions": ["ollama"],
}


def fail(message):
    print(f"FAILED: {message}")
    sys.exit(1)


def read_json(relative_path):
    path = ROOT / relative_path
    if not path.is_file():
        fail(f"file not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


def main():
    if not CONFIG.is_file():
        fail(f"file not found: {CONFIG}")
    with open(CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        fail("config.yaml is empty or not a key/value file")

    # 1. Every setting is present
    for section, keys in REQUIRED.items():
        if not isinstance(cfg.get(section), dict):
            fail(f"missing section: {section}")
        for key in keys:
            if key not in cfg[section]:
                fail(f"missing setting: {section}.{key}")

    # 2. Settings agree with each other
    for name in ("llm", "embedding"):
        s = cfg[name]
        expected = f"http://{s['host']}:{s['port']}/v1"
        if s["base_url"] != expected:
            fail(f"{name}.base_url should be {expected}")
    if cfg["llm"]["port"] == cfg["embedding"]["port"]:
        fail("llm and embedding must use different ports")
    size = cfg["chunking"]["size_tokens"]
    overlap = cfg["chunking"]["overlap_tokens"]
    if not 0 <= overlap < size < cfg["llm"]["context_size"]:
        fail("need: 0 <= overlap < chunk size < context size")
    limit = cfg["data"]["question_limit"]
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        fail("data.question_limit must be a positive number or null")
    for key, value in cfg["paths"].items():
        if Path(value).is_absolute() or ":" in value:
            fail(f"paths.{key} must be a relative path")

    # 3. The data matches the settings (frozen files in data/clean/)
    corpus = read_json(cfg["data"]["corpus_file"])
    questions = read_json(cfg["data"]["questions_file"])
    available = {doc["doc_id"] for doc in corpus}
    if not cfg["data"]["documents"]:
        fail("data.documents is empty")
    if len({q["uid"] for q in questions}) != len(questions):
        fail("question uids in the questions file are not unique")
    for name in cfg["data"]["documents"]:
        if name not in available:
            fail(f"document not in corpus file: {name}")
        doc = next(d for d in corpus if d["doc_id"] == name)
        count = sum(q["source"] == name for q in questions)
        if count == 0:
            fail(f"no questions for document: {name}")
        print(f"{name}: {len(doc['text']):,} characters, {count} questions")

    print(f"LLM:       {cfg['llm']['model']} at {cfg['llm']['base_url']}")
    print(f"Embedding: {cfg['embedding']['model']} at {cfg['embedding']['base_url']}")
    print(f"Chunking:  {size} tokens, overlap {overlap}")
    print(f"Question limit: {limit if limit is not None else 'all'}")
    print("OK: config.yaml passed all checks")


if __name__ == "__main__":
    main()