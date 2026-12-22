"""Build the LightRAG index of ONE document.

    python lightrag_pipeline/index.py --document Novel-25646
Run the same command again to continue (LLM replies are cached).
Exit codes: 0 done, 3 time limit, 4 document not processed.
"""
import argparse
import asyncio
import json
import os
import shutil
import sys
import time
from functools import partial
from importlib.metadata import version
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data_loader import load_data
from common.utils import check_servers, index_dir, load_config, save_info

SETTINGS = yaml.safe_load(
    (ROOT / "lightrag_pipeline" / "settings.yaml").read_text(encoding="utf-8"))
# LightRAG reads this when it is imported, so set it first
os.environ["MAX_EXTRACT_INPUT_TOKENS"] = str(SETTINGS["max_extract_input_tokens"])

from lightrag import LightRAG
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc


def make_rag(cfg, folder):
    llm, emb = cfg["llm"], cfg["embedding"]

    async def llm_func(prompt, system_prompt=None, history_messages=None, **kwargs):
        kwargs.setdefault("temperature", llm["temperature"])
        kwargs.setdefault("seed", cfg["project"]["seed"])
        kwargs.setdefault("max_tokens", SETTINGS["max_output_tokens"])
        kwargs.setdefault("timeout", 600)
        # Optional: add frequency_penalty to settings.yaml only if replies still loop
        if "frequency_penalty" in SETTINGS:
            kwargs.setdefault("frequency_penalty", SETTINGS["frequency_penalty"])
        return await openai_complete_if_cache(
            llm["model"], prompt, system_prompt=system_prompt,
            history_messages=history_messages or [],
            base_url=llm["base_url"], api_key=llm["api_key"], **kwargs)

    return LightRAG(
        working_dir=str(folder),
        llm_model_func=llm_func,
        llm_model_name=llm["model"],
        llm_model_max_async=llm["parallel_requests"],
        default_llm_timeout=SETTINGS["llm_timeout"],
        embedding_func=EmbeddingFunc(
            embedding_dim=emb["dimension"],
            max_token_size=4096,
            func=partial(openai_embed.func, model=emb["model"],
                         base_url=emb["base_url"], api_key=emb["api_key"])),
        embedding_func_max_async=emb["parallel_requests"],
        chunk_token_size=cfg["chunking"]["size_tokens"],
        chunk_overlap_token_size=cfg["chunking"]["overlap_tokens"],
        tiktoken_model_name="gpt-4o-mini",          # = o200k_base
        entity_extract_max_gleaning=SETTINGS["max_gleaning"],
        max_parallel_insert=1,
        entity_extraction_use_json=SETTINGS["use_json"],
        entity_extract_max_records=SETTINGS["max_records"],
        entity_extract_max_entities=SETTINGS["max_entities"],
    )


async def save_cache_regularly(rag):
    """Write the LLM cache to disk every minute, so a stopped session loses little."""
    while True:
        await asyncio.sleep(60)
        await rag.llm_response_cache.index_done_callback()


def field(record, name):
    """LightRAG returns a status record as a dict or an object, depending on storage."""
    return record.get(name) if isinstance(record, dict) else getattr(record, name, None)


async def build(cfg, folder, doc, retries):
    rag = make_rag(cfg, folder)
    await rag.initialize_storages()
    saver = asyncio.create_task(save_cache_regularly(rag))
    name = doc["doc_id"]
    try:
        for attempt in range(1, retries + 2):
            record = (await rag.aget_docs_by_ids(name)).get(name)
            if record is None:
                await rag.ainsert(doc["text"], ids=[name], file_paths=[f"{name}.txt"])
            elif field(record, "status") != "processed":
                await rag.apipeline_process_enqueue_documents()   # resume
            record = (await rag.aget_docs_by_ids(name)).get(name)
            if record and field(record, "status") == "processed":
                return field(record, "chunks_count")
            error = field(record, "error_msg") if record else "document was not stored"
            print(f"Attempt {attempt} failed: {error}", flush=True)
        return None
    finally:
        saver.cancel()
        await rag.llm_response_cache.index_done_callback()
        await rag.finalize_storages()


def restore(folder, source):
    """Copy a saved run folder (from an earlier session) if this one is empty."""
    if any(folder.iterdir()):
        return
    for path in [Path(source), *Path(source).rglob(folder.name)]:
        if path.is_dir() and path.name == folder.name and path.parents[1].name == "lightrag":
            shutil.copytree(path, folder, dirs_exist_ok=True)
            print(f"Restored {path}")
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--document", required=True)
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--stall-minutes", type=float, default=30)   # sent by run_queue, unused
    ap.add_argument("--cache-from", help="folder with a saved lightrag output")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    cfg["data"]["documents"] = [args.document]
    doc = load_data([args.document])[0][0]
    folder = index_dir(cfg, "lightrag")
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

    start = time.time()
    timeout = args.max_hours * 3600 if args.max_hours else None

    async def limited():
        return await asyncio.wait_for(build(cfg, folder, doc, args.retries), timeout)

    try:
        chunks = asyncio.run(limited())
    except asyncio.TimeoutError:
        print("STOPPED: time limit. Run the same command again.")
        sys.exit(3)
    finally:
        log = folder / "index_seconds.json"
        runs = json.loads(log.read_text()) if log.exists() else []
        runs.append(round(time.time() - start, 1))
        log.write_text(json.dumps(runs))

    if chunks is None:
        print("FAILED: not processed. DONE.txt not written. Run again.")
        sys.exit(4)

    import networkx as nx
    graph = nx.read_graphml(folder / "graph_chunk_entity_relation.graphml")
    counts = {"chunks": chunks, "entities": graph.number_of_nodes(),
              "relationships": graph.number_of_edges()}
    print(counts)
    if not counts["entities"] or not counts["relationships"]:
        sys.exit("FAILED: the graph is empty")
    save_info(cfg, "lightrag", {
        "lightrag_version": version("lightrag-hku"), "documents": [args.document],
        "index_seconds": round(sum(runs), 1), "index_seconds_per_run": runs,
        "counts": counts, "settings": SETTINGS})
    done.write_text(args.document, encoding="utf-8")
    print(f"OK: LightRAG index built in {folder}")


if __name__ == "__main__":
    main()