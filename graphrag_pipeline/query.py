"""Answer the questions of one document with its finished GraphRAG index.

Test:    python graphrag_pipeline/query.py --document Novel-4128 --limit 3
All:     python graphrag_pipeline/query.py --document Novel-4128
Global:  python graphrag_pipeline/query.py --document Novel-4128 --method global
Resume:  run the same command again; answered questions are skipped.

Answers go to results/graphrag/novel_<run>.jsonl (local) and
results/graphrag/novel_<run>__<method>.jsonl (global, basic).
Failed questions are written to the same name with the ending .errors.log
"""
import argparse
import asyncio
import json
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data_loader import load_data
from common.utils import (default_run, index_dir, load_config, remaining,
                          require_servers, results_file, save_answer)

# Tables each method needs (names of the DataReader methods)
TABLES = {
    "local": ["communities", "community_reports", "text_units",
              "relationships", "entities"],
    "global": ["communities", "community_reports", "entities"],
    "basic": ["text_units"],
}
CHUNK_CHARS = 500


async def load_tables(config, method):
    """Read the parquet tables of the index once."""
    from graphrag.data_model.data_reader import DataReader
    from graphrag_storage.storage_factory import create_storage
    from graphrag_storage.tables.table_provider_factory import create_table_provider

    storage = create_storage(config.output_storage)
    reader = DataReader(create_table_provider(config.table_provider, storage=storage))
    return {name: await getattr(reader, name)() for name in TABLES[method]}


async def ask(config, tables, method, text, args):
    """One question. Returns (response, context)."""
    import graphrag.api as api
    if method == "local":
        return await api.local_search(
            config=config, entities=tables["entities"],
            communities=tables["communities"],
            community_reports=tables["community_reports"],
            text_units=tables["text_units"], relationships=tables["relationships"],
            covariates=None, community_level=args.community_level,
            response_type=args.response_type, query=text)
    if method == "global":
        # VERIFY: with --community-level 2, check that details.retrieved_rows.reports
        # is above 0 in the first global answers (the index must have reports at that level)
        return await api.global_search(
            config=config, entities=tables["entities"],
            communities=tables["communities"],
            community_reports=tables["community_reports"],
            community_level=args.community_level, dynamic_community_selection=False,
            response_type=args.response_type, query=text)
    return await api.basic_search(
        config=config, text_units=tables["text_units"],
        response_type=args.response_type, query=text)


def describe(context, method, args, run):
    """What was retrieved: rows per table, and the chunk texts cut to 500 characters.

    In the context tables 'sources' are text chunks and 'reports' are community
    reports. Rows with in_context == False were candidates that did not fit.
    # VERIFY: these table names come from the GraphRAG 3.3.0 source, not from a live
    # run. After the 3-question test, open the answers file and check that
    # details.retrieved_rows is not empty and details.chunks has texts.
    """
    if isinstance(context, dict):
        tables = list(context.items())
    elif isinstance(context, list):
        tables = [(f"table_{i}", df) for i, df in enumerate(context)]
    else:
        tables = []
    rows, chunks = {}, []
    for name, df in tables:
        if not isinstance(df, pd.DataFrame):
            continue
        if "in_context" in df.columns:
            df = df[df["in_context"].astype(bool)]
        rows[name] = len(df)
        if name in ("sources", "reports"):
            column = next((c for c in ("text", "content", "summary")
                           if c in df.columns), None)
            if column:
                for _, row in df.iterrows():
                    chunks.append({"table": name, "id": str(row.get("id", "")),
                                   "text": str(row[column])[:CHUNK_CHARS]})
    if isinstance(context, str):
        chunks.append({"table": "context", "id": "", "text": context[:CHUNK_CHARS]})
    return {"method": method, "index_run": run, "response_type": args.response_type,
            "community_level": None if method == "basic" else args.community_level,
            "retrieved_rows": rows, "chunks": chunks}


def as_text(response):
    return response if isinstance(response, str) else json.dumps(
        response, ensure_ascii=False, default=str)


def log_error(path, question, error_text):
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {question['uid']}\n"
                f"{error_text}\n")


async def answer_all(args, config, run, todo, out_path):
    """Answer every question in `todo`. Returns the exit code."""
    tables = await load_tables(config, args.method)
    print("Loaded: " + ", ".join(f"{n}={len(df)}" for n, df in tables.items()))
    error_path = out_path.with_suffix(".errors.log")
    in_a_row = 0
    for i, q in enumerate(todo, 1):
        start = time.perf_counter()
        try:
            response, context = await ask(config, tables, args.method, q["question"], args)
            save_answer(out_path, q, as_text(response), time.perf_counter() - start,
                        details=describe(context, args.method, args, run))
        except Exception:
            in_a_row += 1
            log_error(error_path, q, traceback.format_exc())
            print(f"[{i}/{len(todo)}] FAILED {q['uid']} ({in_a_row} in a row; "
                  f"see {error_path.name})")
            if in_a_row >= args.max_failures:
                print(f"STOPPED after {in_a_row} failures in a row. Check the servers "
                      "and the error log, then run the same command to continue.")
                return 1
            continue
        in_a_row = 0
        print(f"[{i}/{len(todo)}] {q['uid']} ({q['question_type']}) "
              f"{time.perf_counter() - start:.1f}s")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--document", nargs="+",
                        help="document id(s); default: all in config.yaml (shared index)")
    parser.add_argument("--run", help="run name (default: clean__<document>)")
    parser.add_argument("--method", choices=sorted(TABLES), default="local")
    parser.add_argument("--response-type", default="Multiple Paragraphs")
    parser.add_argument("--community-level", type=int, default=2)
    parser.add_argument("--limit", type=int,
                        help="only the first N questions (after --types)")
    parser.add_argument("--types", nargs="+", help="only these question types")
    parser.add_argument("--max-failures", type=int, default=5,
                        help="stop after this many failures in a row")
    args = parser.parse_args()

    cfg = load_config()
    documents, questions = load_data(args.document)
    names = sorted(d["doc_id"] for d in documents)
    run = args.run or default_run(cfg, names)
    folder = index_dir(cfg, "graphrag", run, create=False)

    done = folder / "DONE.txt"
    if not done.exists():
        sys.exit(f"FAILED: the index {folder.name} is not finished (no DONE.txt). "
                 f"Run: python graphrag_pipeline/index.py --document {' '.join(names)}")
    built = done.read_text(encoding="utf-8").split()
    if not set(names) <= set(built):
        sys.exit(f"FAILED: index {folder.name} contains {built}, not {names}.")
    require_servers(cfg)

    if args.types:
        wanted = {t.lower() for t in args.types}
        known = sorted({q["question_type"] for q in questions})
        if not wanted <= {t.lower() for t in known}:
            sys.exit(f"FAILED: unknown --types. Question types are: {known}")
        questions = [q for q in questions if q["question_type"].lower() in wanted]
    if args.limit:
        questions = questions[:args.limit]

    out_path = results_file(cfg, "graphrag", run,
                            None if args.method == "local" else args.method)
    todo = remaining(questions, out_path)
    print(f"{len(questions)} questions, {len(questions) - len(todo)} already answered, "
          f"{len(todo)} to do -> {out_path.relative_to(ROOT)}")
    if not todo:
        return 0

    from graphrag.config.load_config import load_config as load_graphrag_config
    # NOTE: this moves the working directory into the run folder (GraphRAG
    # resolves its relative paths from there), so every path here is absolute.
    config = load_graphrag_config(root_dir=folder)
    return asyncio.run(answer_all(args, config, run, todo, out_path))


if __name__ == "__main__":
    sys.exit(main())
