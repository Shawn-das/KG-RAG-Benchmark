"""Answer the questions of one document with its GraphRAG index.

Run (servers must be running, the index must be built):
    python graphrag_pipeline/query.py                          # one index over all documents in config.yaml
    python graphrag_pipeline/query.py --document Novel-4128    # one document with its own index
    python graphrag_pipeline/query.py --document Novel-4128 --limit 5       # quick test
    python graphrag_pipeline/query.py --document Novel-4128 --method global
    python graphrag_pipeline/query.py --document Novel-4128 --types "Fact Retrieval" "Complex Reasoning"

Each answer is written to results/graphrag/ as soon as it is ready, so a stopped
run continues where it stopped when you start it again.
"""
import argparse
import asyncio
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data_loader import load_data
from common.utils import (check_servers, default_run, index_dir, is_built,
                          load_config, remaining, results_file, save_answer, timer)

METHODS = ("local", "global", "basic")


def load_index(folder, method):
    """Load GraphRAG's settings and the tables that one search method needs."""
    from graphrag.config.load_config import load_config as load_graphrag_config
    from graphrag.data_model.data_reader import DataReader
    from graphrag_storage import create_storage
    from graphrag_storage.tables.table_provider_factory import create_table_provider

    config = load_graphrag_config(root_dir=folder)
    storage = create_storage(config.output_storage)
    reader = DataReader(create_table_provider(config.table_provider, storage=storage))
    needed = {
        "local": ["communities", "community_reports", "text_units", "relationships", "entities"],
        "global": ["communities", "community_reports", "entities"],
        "basic": ["text_units"],
    }[method]
    tables = {name: asyncio.run(getattr(reader, name)()) for name in needed}
    return config, tables


def describe_context(context):
    """Small record of what the search put in front of the model."""
    if not isinstance(context, dict):
        return {"context": str(context)[:2000]}
    info = {}
    for name, table in context.items():
        if hasattr(table, "__len__") and not isinstance(table, str):
            info[f"{name}_rows"] = len(table)
    # The retrieved text chunks, cut short, so you can check what the model saw
    sources = context.get("sources")
    if sources is not None and hasattr(sources, "to_dict"):
        info["sources"] = [str(r.get("text", ""))[:500] for r in sources.to_dict("records")]
    return info


def make_answer_function(config, tables, method, response_type, community_level):
    import graphrag.api as api

    loop = asyncio.new_event_loop()   # one loop for the whole run

    def answer(question):
        if method == "local":
            response, context = loop.run_until_complete(api.local_search(
                config=config, entities=tables["entities"],
                communities=tables["communities"],
                community_reports=tables["community_reports"],
                text_units=tables["text_units"],
                relationships=tables["relationships"], covariates=None,
                community_level=community_level, response_type=response_type,
                query=question["question"]))
        elif method == "global":
            response, context = loop.run_until_complete(api.global_search(
                config=config, entities=tables["entities"],
                communities=tables["communities"],
                community_reports=tables["community_reports"],
                community_level=community_level, dynamic_community_selection=False,
                response_type=response_type, query=question["question"]))
        else:
            response, context = loop.run_until_complete(api.basic_search(
                config=config, text_units=tables["text_units"],
                response_type=response_type, query=question["question"]))
        return str(response), {"method": method, **describe_context(context)}

    return answer, loop.close


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--document", default=None,
                        help="document id, e.g. Novel-4128 (default: all documents of config.yaml, one shared index)")
    parser.add_argument("--run", default=None, help="index run name (default: clean__<document>)")
    parser.add_argument("--method", default="local", choices=METHODS)
    parser.add_argument("--response-type", default="Multiple Paragraphs",
                        help="GraphRAG's default is 'Multiple Paragraphs'")
    parser.add_argument("--community-level", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--types", nargs="+", default=None,
                        help='only these question types, e.g. "Fact Retrieval"')
    parser.add_argument("--max-failures", type=int, default=5,
                        help="stop after this many failed questions in a row")
    args = parser.parse_args()

    cfg = load_config()
    if args.document:
        cfg["data"]["documents"] = [args.document]
    names = list(cfg["data"]["documents"])
    label = args.document or f"{len(names)} documents"
    run = args.run or default_run(cfg)
    folder = index_dir(cfg, "graphrag", run)
    if not is_built(folder, names):
        how = f" --document {args.document}" if args.document else ""
        sys.exit(f"FAILED: no finished index for {label} in {folder}.\n"
                 f"Build it first: python graphrag_pipeline/index.py{how}")
    check_servers(cfg)

    _, questions = load_data(names)
    if args.types:
        questions = [q for q in questions if q["question_type"] in args.types]
    if args.limit:
        questions = questions[:args.limit]
    # Answers of other methods go to their own file, so methods are never mixed
    out = results_file(cfg, "graphrag", run if args.method == "local" else f"{run}__{args.method}")
    todo = remaining(questions, out)
    print(f"{label}: {len(questions)} questions, {len(questions) - len(todo)} already "
          f"answered, {len(todo)} to do ({args.method} search, graphrag {version('graphrag')})")
    if not todo:
        return

    config, tables = load_index(folder, args.method)
    answer, close = make_answer_function(config, tables, args.method,
                                         args.response_type, args.community_level)
    errors = out.with_suffix(".errors.log")
    failed_in_a_row = failed = 0
    with timer("answering") as t:
        for i, q in enumerate(todo, 1):
            try:
                with timer(f"[{i}/{len(todo)}] {q['uid']}") as one:
                    text, details = answer(q)
                save_answer(out, q, text, one["seconds"], details)
                failed_in_a_row = 0
            except Exception as error:          # one bad question must not stop the run
                failed += 1
                failed_in_a_row += 1
                print(f"  FAILED {q['uid']}: {error}")
                with open(errors, "a", encoding="utf-8") as f:
                    f.write(f"{q['uid']}\t{type(error).__name__}: {error}\n")
                if failed_in_a_row >= args.max_failures:
                    close()
                    sys.exit(f"STOPPED: {failed_in_a_row} failures in a row. "
                             f"Are the servers still running? Errors: {errors}")
    close()
    print(f"Done: {len(todo) - failed} answered, {failed} failed. Results: {out}")


if __name__ == "__main__":
    main()
