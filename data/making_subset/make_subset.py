#!/usr/bin/env python3
"""Freeze the final selection: 3 novels and all their questions, taken from data/processed/.

    python scripts/make_subset.py            build data/clean/
    python scripts/make_subset.py --verify   re-check data/clean/ and write nothing

data/processed/ and data/raw/ are only read. Any failed check stops the run; nothing is fixed silently.
"""
import hashlib
import json
import re
import sys
import textwrap
from collections import Counter
from itertools import zip_longest
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "data" / "processed").is_dir())  # works from any folder
PROCESSED, RAW = ROOT / "data" / "processed", ROOT / "data" / "raw"
OUT = ROOT / "data" / "clean"  # rename the output folder here
IDS = ["Novel-25646", "Novel-40700", "Novel-47558"]  # Novel-4128 was replaced: indexing it kept hanging
EXPECTED = {"Novel-25646": 104, "Novel-40700": 102, "Novel-47558": 108}  # questions per document, before any drop
DUPLICATE_IDS = {"Novel-55f0c0e2"}  # one question id used in two documents of processed/ (Novel-4128 and Novel-47558)
STOP = set("that with from this were have what which their about into".split())


# ---------- helpers ----------
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes().decode("utf-8"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:  # LF everywhere -> same hash on every OS
        f.write(json.dumps(obj, ensure_ascii=False, indent=2))


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    if not ok:
        sys.exit(f"\nSTOPPED: {name}. Nothing was fixed; look at the output above.")


def fingerprint():
    """SHA-256 of every json file in processed/ and raw/, to prove they stay untouched."""
    return {p.relative_to(ROOT).as_posix(): sha(p) for d in (PROCESSED, RAW) for p in sorted(d.glob("*.json"))}


# ---------- duplicate question ids ----------
def words(text):
    return {w.lower() for w in re.findall(r"[A-Za-z]{4,}", text)} - STOP


def fits(q):
    """Share of the evidence's words that also appear in the question + answer (0 to 1)."""
    ev = words(" ".join(q["evidence"]))
    return len(ev & words(q["question"] + " " + q["answer"])) / len(ev) if ev else 0.0


def show(a, b, w=48):
    """Print two records side by side."""
    fmt = lambda v: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    print(f"  {'':<19}{a['source']:<{w}} | {b['source']}")
    for key in a:
        rows = zip_longest(textwrap.wrap(fmt(a[key]), w) or [""], textwrap.wrap(fmt(b[key]), w) or [""], fillvalue="")
        for i, (left, right) in enumerate(rows):
            print(f"  {key if i == 0 else '':<19}{left:<{w}} | {right}")


def resolve_duplicates(questions):
    """Two records share an id: keep the one whose evidence fits its question, drop the other.
    If neither (or both) fits, drop both. Returns {uid: reason} for the records that are dropped."""
    count = Counter(q["uid"].split("::", 1)[1] for q in questions)
    found = {i for i, n in count.items() if n > 1}
    check("the duplicated ids are exactly the expected ones", found == DUPLICATE_IDS, f"found {sorted(found)}")
    dropped = {}
    for dup in sorted(found):
        pair = [q for q in questions if q["uid"].endswith("::" + dup)]
        check(f"{dup} occurs exactly twice", len(pair) == 2)
        print(f"\n  Both records with id {dup}:\n")
        show(*pair)
        print()
        good = [q for q in pair if fits(q) >= 0.5]
        for q in pair:
            print(f"  {q['uid']}: {fits(q):.0%} of its evidence words appear in its own question+answer")
            if len(good) != 1:
                dropped[q["uid"]] = f"duplicate id {dup}; could not tell which record is right, so both were dropped"
            elif q is not good[0]:
                dropped[q["uid"]] = (f"duplicate id {dup}; its evidence does not match its own question/answer "
                                     f"(only {fits(q):.0%} of the evidence words appear in them); "
                                     f"{good[0]['uid']} fits ({fits(good[0]):.0%}) and was kept")
    return {u: r for u, r in dropped.items() if u.split("::")[0] in IDS}  # only the ones that matter for the selected documents


# ---------- checks shared by build and --verify ----------
def check_output(docs, questions, src_docs, src_questions, dropped):
    src_doc = {d["doc_id"]: d for d in src_docs}
    src_q = {q["uid"]: q for q in src_questions}
    per_doc, gone = Counter(q["source"] for q in questions), Counter(u.split("::")[0] for u in dropped)
    check("exactly the three documents", sorted(d["doc_id"] for d in docs) == sorted(IDS))
    check("every question's source is one of the three", all(q["source"] in IDS for q in questions))
    check("no uid appears twice", len({q["uid"] for q in questions}) == len(questions))
    check("no question is missing 'answer' or has an empty answer",
          all(isinstance(q.get("answer"), str) and q["answer"].strip() for q in questions))
    check("counts = expected counts minus dropped", all(per_doc[i] == EXPECTED[i] - gone[i] for i in IDS),
          f"{dict(per_doc)}, total {len(questions)}")
    check("documents (text included) are identical to processed/", all(d == src_doc.get(d["doc_id"]) for d in docs))
    check("every question is identical to its processed/ record", all(src_q.get(q["uid"]) == q for q in questions))


def flat(value):
    if isinstance(value, list):
        return [x for item in value for x in flat(item)]
    return [value] if value else []


def check_against_raw(docs, questions):
    """processed/ must be an up-to-date copy of raw/ (the same cleaning as common/data_loader.py)."""
    raw_text = {d["corpus_name"]: d["context"].strip() for d in load(RAW / "novel.json")}
    check("document text == raw text (edge whitespace stripped)", all(d["text"] == raw_text[d["doc_id"]] for d in docs))
    cleaned = {f"{q['source']}::{q['id']}": {
        "uid": f"{q['source']}::{q['id']}", "source": q["source"], "question": q["question"].strip(),
        "answer": q["answer"].strip(), "question_type": q["question_type"], "evidence": flat(q.get("evidence")),
        "evidence_relations": flat(q.get("evidence_triple", q.get("evidence_relations")))}
        for q in load(RAW / "novel_questions.json") if q["source"] in IDS}
    check("every question == its raw question after the standard cleaning",
          all(cleaned.get(q["uid"]) == q for q in questions), f"{len(questions)} compared")


# ---------- build / verify ----------
def build():
    before = fingerprint()
    src_docs, src_questions = load(PROCESSED / "novel.json"), load(PROCESSED / "novel_questions.json")

    print("1. Select")
    docs = [d for d in src_docs if d["doc_id"] in IDS]
    questions = [q for q in src_questions if q["source"] in IDS]
    check("each of the three documents appears once", sorted(d["doc_id"] for d in docs) == sorted(IDS))
    check("question counts match the expected numbers", dict(Counter(q["source"] for q in questions)) == EXPECTED,
          f"total {len(questions)}")
    check("uids are unique", len({q["uid"] for q in questions}) == len(questions))

    print("\n2. Cross-check processed/ against raw/")
    check_against_raw(docs, questions)

    print("\n3. Duplicate question ids")
    dropped = resolve_duplicates(src_questions)  # looked up in all of processed/, the other copy may be in a document we no longer use
    kept = [q for q in questions if q["uid"] not in dropped]

    print("\n4. Check, write, check again")
    check_output(docs, kept, src_docs, src_questions, dropped)  # nothing is written unless this passes
    save(OUT / "documents.json", docs)
    save(OUT / "questions.json", kept)
    check("files read back from disk equal the selection", load(OUT / "documents.json") == docs
          and load(OUT / "questions.json") == kept)
    save(OUT / "manifest.json", {
        "taken_from": {k: v for k, v in before.items() if k.endswith(("novel.json", "novel_questions.json"))},
        "documents": {d["doc_id"]: {
            "characters": len(d["text"]),
            "questions": sum(q["source"] == d["doc_id"] for q in kept),
            "questions_per_type": dict(sorted(Counter(q["question_type"] for q in kept if q["source"] == d["doc_id"]).items())),
        } for d in docs},
        "total_questions": len(kept),
        "total_before_dropping": len(questions),
        "dropped_questions": [{"uid": u, "reason": r} for u, r in dropped.items()],
        "output_files": {n: sha(OUT / n) for n in ("documents.json", "questions.json")},  # manifest can't hash itself
    })
    check("data/processed/ and data/raw/ are untouched", fingerprint() == before)
    print("\nDone. " + ", ".join(f"{i}: {sum(q['source'] == i for q in kept)} questions" for i in IDS))


def verify():
    print("Verify data/clean/ against data/processed/ and data/raw/")
    manifest = load(OUT / "manifest.json")
    now = fingerprint()
    check("input files are unchanged since the selection was made", all(now.get(k) == v for k, v in manifest["taken_from"].items()))
    check("output files match the manifest hashes", all(sha(OUT / n) == h for n, h in manifest["output_files"].items()))
    docs, questions = load(OUT / "documents.json"), load(OUT / "questions.json")
    dropped = {d["uid"]: d["reason"] for d in manifest["dropped_questions"]}
    check_output(docs, questions, load(PROCESSED / "novel.json"), load(PROCESSED / "novel_questions.json"), dropped)
    check_against_raw(docs, questions)
    print("\nAll checks passed - the frozen set is intact.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # never crash on a Windows console
    verify() if "--verify" in sys.argv else build()