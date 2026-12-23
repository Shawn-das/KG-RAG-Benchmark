"""Build the HippoRAG 2 index of ONE document.

    python hipporag2_pipeline/index.py --document Novel-25646
Run the same command again to continue (LLM replies are cached).
--accept-gaps  finish even if some chunks failed (recorded in KNOWN_GAP.txt)
Exit codes: 0 done, 3 time limit, 4 chunks failed.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import types
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["CUDA_VISIBLE_DEVICES"] = "1"      # similarity search uses the freer GPU
os.environ["OPENAI_API_KEY"] = "ollama"       # dummy value


def stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module


# Offline-mode libraries that this pipeline never uses
stub("vllm", LLM=object, SamplingParams=object)
stub("vllm.model_executor")
stub("vllm.model_executor.guided_decoding")
stub("vllm.model_executor.guided_decoding.guided_fields", GuidedDecodingRequest=object)
stub("gritlm", GritLM=object)

import tiktoken
import yaml
from hipporag import HippoRAG
from hipporag.utils.config_utils import BaseConfig

from common.data_loader import load_data
from common.utils import check_servers, index_dir, load_config, save_info

SETTINGS = yaml.safe_load(
    (ROOT / "hipporag2_pipeline" / "settings.yaml").read_text(encoding="utf-8"))


def make_chunks(text, size, overlap):
    enc = tiktoken.get_encoding("o200k_base")
    tokens = enc.encode(text)
    chunks = []
    for start in range(0, len(tokens), size - overlap):
        chunks.append(enc.decode(tokens[start:start + size]))
        if start + size >= len(tokens):
            break
    return chunks


def json_format(key, item):
    """Force the reply into {key: [...]}. HippoRAG silently ignores any other shape."""
    schema = {"type": "object", "required": [key],
              "properties": {key: {"type": "array", "items": item}}}
    return {"type": "json_schema", "json_schema": {"name": key, "schema": schema}}


TEXT = {"type": "string"}
FORMATS = {
    "ner": json_format("named_entities", TEXT),
    "triple_extraction": json_format(
        "triples", {"type": "array", "items": TEXT, "minItems": 3, "maxItems": 3}),
}


# Used only when the normal request fails (for example, a reply that never ends)
FALLBACKS = [
    {},
    {"max_completion_tokens": 2048, "frequency_penalty": 0.3},
    {"max_completion_tokens": 1024, "frequency_penalty": 0.8},
]


def make_model(cfg, folder, errors):
    llm, emb = cfg["llm"], cfg["embedding"]
    config = BaseConfig(
        save_dir=str(folder),
        llm_name=llm["model"],
        llm_base_url=llm["base_url"],
        embedding_model_name=SETTINGS["embedding_alias"],
        embedding_base_url=emb["base_url"],
        embedding_batch_size=SETTINGS["embedding_batch_size"],
        max_new_tokens=SETTINGS["max_new_tokens"],
        temperature=llm["temperature"],
        seed=cfg["project"]["seed"],
        synonymy_edge_sim_threshold=SETTINGS["synonymy_edge_sim_threshold"],
        openie_mode="online",
    )
    model = HippoRAG(global_config=config)

    # Send only as many requests as the server can run, so none time out in a queue
    slots = threading.Semaphore(llm["parallel_requests"])
    # The client's own retries only repeat the same slow request
    model.llm_model.openai_client = model.llm_model.openai_client.with_options(max_retries=0)
    infer = model.llm_model.infer
    current = threading.local()      # which extraction step this thread is running

    def limited_infer(*args, **kwargs):
        if getattr(current, "step", None) in FORMATS:
            kwargs["response_format"] = FORMATS[current.step]
        with slots:
            for level, change in enumerate(FALLBACKS):
                try:
                    result = infer(*args, **{**kwargs, **change})
                except Exception as error:
                    if level == len(FALLBACKS) - 1:
                        raise
                    print(f"\nRequest failed, trying fallback {level + 1}: {error}", flush=True)
                    continue
                if level:
                    print(f"\nFALLBACK {level} succeeded with {change}", flush=True)
                return result

    model.llm_model.infer = limited_infer

    # HippoRAG hides extraction errors (it returns empty results), so record them
    def watch(name):
        original = getattr(model.openie, name)

        def wrapper(*args, **kwargs):
            current.step = name
            result = original(*args, **kwargs)
            if "error" in result.metadata:
                errors.append(f"{name} {result.chunk_id}: {result.metadata['error']}")
            elif name == "ner" and not result.unique_entities:
                errors.append(f"ner {result.chunk_id}: no entities: {result.response[:120]!r}")
            elif name == "triple_extraction" and not result.triples:
                errors.append(f"triples {result.chunk_id}: none: {result.response[:120]!r}")
            return result

        setattr(model.openie, name, wrapper)

    watch("ner")
    watch("triple_extraction")
    return model


def clear_partial(cfg, folder):
    """Remove the graph and extraction results. The LLM cache is kept."""
    for path in folder.iterdir():
        if path.name in ("llm_cache", "index_seconds.json"):
            continue
        shutil.rmtree(path) if path.is_dir() else path.unlink()


def add_seconds(folder, seconds):
    log = folder / "index_seconds.json"
    runs = json.loads(log.read_text()) if log.exists() else []
    runs.append(round(seconds, 1))
    log.write_text(json.dumps(runs))
    return runs


def restore(folder, source):
    if any(folder.iterdir()):
        return
    for path in [Path(source), *Path(source).rglob(folder.name)]:
        if path.is_dir() and path.name == folder.name and path.parents[1].name == "hipporag2":
            shutil.copytree(path, folder, dirs_exist_ok=True)
            print(f"Restored {path}")
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--document", required=True)
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--stall-minutes", type=float, default=30)   # sent by run_queue, unused
    ap.add_argument("--cache-from", help="folder with a saved hipporag2 output")
    ap.add_argument("--accept-gaps", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    cfg["data"]["documents"] = [args.document]
    doc = load_data([args.document])[0][0]
    folder = index_dir(cfg, "hipporag2")
    if args.force:
        shutil.rmtree(folder)
        folder.mkdir(parents=True)
    if args.cache_from:
        restore(folder, args.cache_from)
    done = folder / "DONE.txt"
    if done.exists():
        print(f"Index already built: {folder}")
        return
    check_servers(cfg)

    emb = cfg["embedding"]
    subprocess.run(["ollama", "cp", emb["model"], SETTINGS["embedding_alias"]], check=True,
                   env={**os.environ, "OLLAMA_HOST": f"{emb['host']}:{emb['port']}"})

    chunks = make_chunks(doc["text"], cfg["chunking"]["size_tokens"],
                         cfg["chunking"]["overlap_tokens"])
    print(f"{args.document}: {len(chunks)} chunks", flush=True)

    start = time.time()

    def out_of_time():
        add_seconds(folder, time.time() - start)
        print("STOPPED: time limit. Run the same command again.", flush=True)
        os._exit(3)          # safe: every LLM reply is already in the SQLite cache

    timer = None
    if args.max_hours:
        timer = threading.Timer(args.max_hours * 3600, out_of_time)
        timer.daemon = True
        timer.start()

    for attempt in range(1, args.retries + 2):
        clear_partial(cfg, folder)
        errors = []
        model = make_model(cfg, folder, errors)
        model.index(docs=chunks)
        if not errors:
            break
        print(f"Attempt {attempt}: {len(errors)} extraction error(s). First:")
        print("  " + errors[0][:300])

    if timer:
        timer.cancel()
    runs = add_seconds(folder, time.time() - start)

    if errors and not args.accept_gaps:
        print("FAILED: DONE.txt not written. Run again, or use --accept-gaps.")
        sys.exit(4)
    if errors:
        (folder / "KNOWN_GAP.txt").write_text("\n".join(errors), encoding="utf-8")

    counts = {"chunks": len(chunks), "nodes": model.graph.vcount(),
              "edges": model.graph.ecount()}
    print(counts)
    if not counts["edges"]:
        sys.exit("FAILED: the graph is empty")
    save_info(cfg, "hipporag2", {
        "hipporag_version": version("hipporag"), "documents": [args.document],
        "index_seconds": round(sum(runs), 1), "index_seconds_per_run": runs,
        "log_errors": len(errors), "counts": counts, "settings": SETTINGS})
    done.write_text(args.document, encoding="utf-8")
    print(f"OK: HippoRAG 2 index built in {folder}")


if __name__ == "__main__":
    main()