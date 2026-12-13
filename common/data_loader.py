import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"


def read(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else [data]


def write(path, rows):
    text = json.dumps(rows, ensure_ascii=False, indent=2)
    path.write_text(text, encoding="utf-8")


def as_list(value):
    """Make text, lists and nested lists into one simple list."""
    if isinstance(value, list):
        return [x for item in value for x in as_list(item)]
    return [value] if value else []


def process(name):
    """Process one dataset: 'novel' or 'medical'."""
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

    write(OUT / f"{name}.json", docs)
    write(OUT / f"{name}_questions.json", questions)
    print(f"{name}: {len(docs)} documents, {len(questions)} questions")


def load_data(documents=None):
    """Return the documents and questions chosen in common/config.yaml.

    Reads the files named by data.corpus_file and data.questions_file, which
    are the frozen files in data/clean/. Every question is returned together
    with the document named in its `source` field.

    documents: optional list of document ids that replaces data.documents
    (used to index and query one document at a time).
    """
    config = ROOT / "common" / "config.yaml"
    data = yaml.safe_load(config.read_text(encoding="utf-8"))["data"]
    all_docs = read(ROOT / data["corpus_file"])
    all_questions = read(ROOT / data["questions_file"])

    docs, questions = [], []
    for name in (documents or data["documents"]):
        found = [d for d in all_docs if d["doc_id"] == name]
        if not found:
            raise ValueError(f"Document not found in {data['corpus_file']}: {name}")
        docs += found
        matching = [q for q in all_questions if q["source"] == name]
        questions += matching[:data["question_limit"]]   # null = all
    return docs, questions


if __name__ == "__main__":
    import sys

    # Rebuilding data/processed/ is NOT needed for the frozen set in data/clean/
    # and would change the files whose hashes make_subset.py --verify checks.
    if "--rebuild-processed" in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        process("novel")
        process("medical")
    docs, questions = load_data()
    print(f"Selected: {len(docs)} document(s), {len(questions)} questions")
    for d in docs:
        n = sum(q["source"] == d["doc_id"] for q in questions)
        print(f"  {d['doc_id']}: {len(d['text']):,} characters, {n} questions")
