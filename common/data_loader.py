"""Load the frozen documents and questions chosen in common/config.yaml.

The files in data/clean/ are frozen (checked by data/making_subset/make_subset.py
--verify). This module only reads them. Running this file only prints what
would be loaded; it never writes anything.
"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "common" / "config.yaml"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"


def read(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data if isinstance(data, list) else [data]


def as_list(value):
    """Make text, lists and nested lists into one simple list."""
    if isinstance(value, list):
        return [x for item in value for x in as_list(item)]
    return [value] if value else []


def process(name):
    """How data/processed/ was made from data/raw/ ('novel' or 'medical').

    NOT called anywhere: data/processed/ is frozen because
    make_subset.py --verify checks its hashes. Kept only as documentation of
    the cleaning rules.
    """
    docs = [{"doc_id": d["corpus_name"], "text": d["context"].strip()}
            for d in read(RAW / f"{name}.json")]
    questions = [{
        "uid": f"{q['source']}::{q['id']}",   # unique ID
        "source": q["source"],                # matches doc_id
        "question": q["question"].strip(),
        "answer": q["answer"].strip(),
        "question_type": q["question_type"],
        "evidence": as_list(q.get("evidence")),
        "evidence_relations": as_list(
            q.get("evidence_triple", q.get("evidence_relations"))),
    } for q in read(RAW / f"{name}_questions.json")]
    return docs, questions


def load_data(documents=None):
    """Return (documents, questions) for the chosen documents.

    documents: a document id, a list of ids, or None for all the documents
    listed in config.yaml (data.documents). Questions are the ones whose
    `source` matches a chosen document, at most data.question_limit per document.
    """
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["data"]
    if isinstance(documents, str):
        documents = [documents]
    names = list(dict.fromkeys(documents or data["documents"]))

    all_docs = read(ROOT / data["corpus_file"])
    all_questions = read(ROOT / data["questions_file"])
    available = [d["doc_id"] for d in all_docs]

    docs, questions = [], []
    for name in names:
        found = [d for d in all_docs if d["doc_id"] == name]
        if not found:
            raise ValueError(f"Document not found: {name}. "
                             f"Available in {data['corpus_file']}: {available}")
        docs += found
        matching = [q for q in all_questions if q["source"] == name]
        questions += matching[:data["question_limit"]]   # null = all
    return docs, questions


if __name__ == "__main__":
    docs, questions = load_data()
    print(f"Selected: {len(docs)} document(s), {len(questions)} questions")
    for d in docs:
        count = sum(q["source"] == d["doc_id"] for q in questions)
        print(f"  {d['doc_id']}: {len(d['text']):,} characters, {count} questions")
