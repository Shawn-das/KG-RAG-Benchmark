# GraphRAG pipeline: what to do, step by step

This builds **one GraphRAG index per novel** (Novel-4128, Novel-25646, Novel-47558)
and answers that novel's questions with it. Everything runs on Kaggle (2x T4)
with local models: `qwen2.5-14b-16k` (LLM, GPU 0) and `bge-m3` (embeddings, GPU 1).
No paid API is used.

Follow the parts in order. Each step says what you should see.

---

## Part 1. On your computer (about 10 minutes)

The Kaggle notebook downloads your code from GitHub, so the new files must be
on GitHub **before** you open Kaggle.

### Step 1. Copy the files into your project

Unzip `graphrag_pipeline_files.zip`. It contains a folder `KG-RAG-Benchmark/`
with the same layout as your project. Copy its contents over your project,
replacing the files that already exist:

| File | New or changed |
|---|---|
| `common/config.yaml` | changed: reads `data/clean/`, three novels |
| `common/data_loader.py` | changed: `load_data(documents=None)`, no longer writes `data/processed/` |
| `common/utils.py` | changed: `default_run`, per-method result files, `require_servers` |
| `common/check_config.py` | changed: checks the `data/clean/` files |
| `common/run_queue.py` | new, optional: indexes several documents in a row |
| `graphrag_pipeline/settings.yaml` | changed: comments only |
| `graphrag_pipeline/index.py` | rewritten |
| `graphrag_pipeline/query.py` | new content (was empty) |
| `graphrag_pipeline/requirements.txt` | changed |
| `graphrag_pipeline/notebook.ipynb` | new content (was empty) |
| `graphrag_pipeline/README.md` | this file |

Do not touch `data/clean/`, `data/raw/` or `data/processed/`.

### Step 2. Check the project (optional but quick)

Needs Python and `pip install pyyaml requests`. Run in the project folder:

```
python common/check_config.py
python data/making_subset/make_subset.py --verify
python common/utils.py
```

You should see `OK: config.yaml passed all checks`, `All checks passed - the
frozen set is intact.` and `OK: utils work`. If one fails, stop and fix it
before going on.

### Step 3. Push to GitHub

```
git add common graphrag_pipeline
git commit -m "GraphRAG pipeline: index, query, notebook"
git push
```

Open the repository on github.com and check that `graphrag_pipeline/index.py`
is there and not empty.

---

## Part 2. First Kaggle session: index one novel

Start with **Novel-4128**. It is the smallest, so it shows quickly if
something is wrong.

### Step 4. Create the notebook

1. On kaggle.com choose **Create, New Notebook**.
2. **File, Import Notebook**, and choose `graphrag_pipeline/notebook.ipynb`.
3. In the right-hand panel (**Session options**):
   - **Accelerator: GPU T4 x2**
   - **Internet: On** (Kaggle may ask you to verify your phone number)
4. If your GitHub repository is **private**: **Add-ons, Secrets**, add a
   secret named `GITHUB_TOKEN` with a GitHub personal access token that can
   read the repository, and tick it for this notebook.

### Step 5. Set the variables (cell 1)

```python
DOC_ARG   = "Novel-4128"
RUN       = ""
MAX_HOURS = 8
RESTORE   = ""
```

| Variable | Meaning |
|---|---|
| `DOC_ARG` | The novel to index. `""` puts all three in one shared index (not the main mode). |
| `RUN` | Leave `""`. The run is then called `clean__Novel-4128`. |
| `MAX_HOURS` | Indexing stops cleanly after this time. A Kaggle session ends after 12 hours, so keep it at 8 to leave time for the question run. |
| `RESTORE` | Path of a saved cache zip. Leave `""` the first time. |

### Step 6. Run cells 1 to 6, one at a time

| Cell | What it does | You should see |
|---|---|---|
| 1 | variables and helper | `Python 3.x.x` |
| 2 | clones the repo and installs GraphRAG | `Name: graphrag`, `Version: 3.3.0` |
| 3 | checks the frozen data | `All checks passed - the frozen set is intact.` |
| 4 | checks `config.yaml` | `OK: config.yaml passed all checks` |
| 5 | starts both model servers (several minutes, downloads about 10 GB) | `OK: LLM server ready` and `OK: embedding server ready` |
| 6 | works out the run name | `Run name: clean__Novel-4128` |

In cell 5, look at the `ollama ps` lines: `PROCESSOR` should say
`100% GPU`. If it says CPU, the accelerator is not set to GPU. Fix the setting
and restart the session.

If cell 3 fails, **stop**. It means the frozen data changed.

### Step 7. Index (cell 7)

Run cell 7. This is the long step.

- Rough time, estimated from the 3 hours recorded for Novel-4128 in your
  thesis plan and assuming time grows with text length: Novel-4128 about 3
  hours, Novel-25646 about 3 hours, Novel-47558 about 4.5 hours. These are
  estimates. Your first run gives the real number.
- Keep the notebook tab open.
- At the end you should see `OK: GraphRAG index built` and
  `INDEX_OK = True`. `outputs/graphrag/novel/clean__Novel-4128/DONE.txt` now
  exists.
- The run length is saved in `results/graphrag/novel_clean__Novel-4128_info.json`
  together with the row counts and all settings.

**If it stops early** (you see `STOPPED: the 8-hour limit was reached`, or the
session is about to end), nothing is lost. Go to Part 4.

### Step 8. Save the cache (cell 8)

Cell 8 always runs, even when indexing stopped. It creates
`cache__clean__Novel-4128.zip` in `/kaggle/working`. This zip holds every
finished model call. **Download it** (right-hand panel, **Output**, the
three dots next to the file, **Download**) before the session ends.

---

## Part 3. Ask the questions

### Step 9. Test with 3 questions (cell 9)

You should see `3 questions, 0 already answered, 3 to do` and then three
lines like `[1/3] Novel-4128::Novel-xxxx (Fact Retrieval) 25.0s`.

Check the answers once: open
`results/graphrag/novel_clean__Novel-4128.jsonl` (file panel, left) and look
at one line.

- `answer` should contain text.
- `details.retrieved_rows` should not be empty, and `details.chunks` should
  contain texts. If they are empty, tell me. This is the one part that could
  not be checked without a live run.

### Step 10. All questions (cell 10)

This answers all 72 questions of Novel-4128 with the `local` method. The 3
answered before are skipped. You can stop and run the cell again at any time:
answered questions are never repeated.

- A failed question is written to
  `results/graphrag/novel_clean__Novel-4128.errors.log` and the run goes on.
  After 5 failures in a row it stops. Then check cell 5 (servers) and run
  cell 10 again.

Other methods write to **different files** (the local method keeps the plain
name):

| Method | File |
|---|---|
| local | `results/graphrag/novel_clean__Novel-4128.jsonl` |
| global | `results/graphrag/novel_clean__Novel-4128__global.jsonl` |
| basic | `results/graphrag/novel_clean__Novel-4128__basic.jsonl` |

To run another method, change the last line of cell 10 to
`sh(qcmd + ["--method", "global"], check=False)` (or `"basic"`).

### Step 11. Save everything (cell 11)

Cell 11 creates two zips in `/kaggle/working`:

- `index__clean__Novel-4128.zip` (the index without the cache)
- `results_graphrag.zip` (answers, info file, error logs)

**Download both**, and also the cache zip from cell 8.

---

## Part 4. If the session ran out of time (continue later)

1. Run cell 8 (cache zip) and download `cache__clean__Novel-4128.zip`.
2. On Kaggle, **Create, New Dataset**, upload that zip, and name the dataset.
3. Open a **new session** (or restart), attach the dataset with **Add Input**,
   and copy the file's path from the Input panel (the copy icon next to the file).
4. In cell 1 set `RESTORE = "<that path>"`. Keep `DOC_ARG` the same.
5. Run cells 1 to 7 again. Cell 6 restores the cache, and cell 7 continues.
   Finished model calls are not repeated.

Do **not** use `--force` to continue. `--force` deletes the whole run folder,
including the cache. Use it only to rebuild from nothing.

---

## Part 5. The other two novels

Repeat Part 2 to Part 3 for each, in a **new session** each time:

1. In cell 1 change `DOC_ARG` to `"Novel-25646"`, then later to `"Novel-47558"`.
2. Leave `RESTORE = ""` (or use a cache zip of that same novel).

Each novel has its own folder, so nothing is mixed:

```
outputs/graphrag/novel/clean__Novel-4128/
outputs/graphrag/novel/clean__Novel-25646/
outputs/graphrag/novel/clean__Novel-47558/
```

Optional: `python common/run_queue.py --max-hours 10` indexes the three novels
in turn, skips finished ones and stops when the time is used up. To use it,
run it in its own cell instead of cell 7:
`sh([sys.executable, "common/run_queue.py", "--max-hours", "10"], check=False)`.
Afterwards set `INDEX_OK = True` and run cells 9 and 10 once for each novel
with `DOC_ARG` set to it.

---

## Part 6. Put the results into your project

On your computer, after downloading the zips:

```
unzip results_graphrag.zip -d results      # creates results/graphrag/...
git add results
git commit -m "GraphRAG answers for Novel-4128"
git push
```

Do not commit `outputs/`. It is git-ignored and it is large. Keep the index
and cache zips on your own storage (for example a private Kaggle Dataset).
To use a saved index again, unzip it into the same place:
`unzip index__clean__Novel-4128.zip -d outputs/graphrag/novel`.

---

## Troubleshooting

| You see | What to do |
|---|---|
| `git clone failed` | Repository is private: add the `GITHUB_TOKEN` secret (Step 4). Or check that you pushed (Step 3). |
| Cell 3: a check shows `FAIL` | The frozen data changed. Restore `data/clean/` from git. Do not continue. |
| `FAILED: settings.yaml and common/config.yaml do not match` | The message lists each difference. Make both files equal. |
| `FAILED: llm server does not answer` or `has no model` | Run cell 5 again. |
| `GPU 1 not found` | The accelerator is not T4 x2. Change it and restart the session. |
| `STOPPED: the 8-hour limit was reached` | Normal. Do Part 4. |
| `FAILED: GraphRAG stopped with an error` | Open the files in `outputs/graphrag/novel/<run>/logs/`. Run cell 7 again: it continues from the cache. |
| `FAILED: empty or missing output` | Same: check the logs. No `DONE.txt` was written. |
| `FAILED: the index ... is not finished` (questions) | Cell 7 did not finish. Run it again. |
| `STOPPED after 5 failures in a row` | Servers probably died. Run cell 5, then cell 10 again. |
| `index ... was started with other documents` | You changed `DOC_ARG` but kept `RUN`. Set `RUN = ""`. |

---

## Reference

| Command | Purpose |
|---|---|
| `python graphrag_pipeline/index.py --document Novel-4128` | build one index |
| `... --max-hours 8` | stop cleanly after 8 hours; run again to continue |
| `... --force` | delete everything of that run, cache included, and rebuild |
| `python graphrag_pipeline/query.py --document Novel-4128` | answer all questions (local) |
| `... --limit 3` | only the first 3 questions |
| `... --method global` | global search, saved in its own file |
| `... --types "Fact Retrieval"` | only one question type |
| `... --community-level 2` | community level for local and global (default 2) |
| `... --response-type "Multiple Paragraphs"` | answer style (default) |
| `python common/run_queue.py --max-hours 10` | index all three novels in turn |

Question types in the data: Fact Retrieval, Complex Reasoning, Contextual
Summarize, Creative Generation.

If you rebuild an index with `--force`, answers already saved for it stay in
`results/graphrag/`. The script lists them. Delete them if you want fresh
answers, because `query.py` skips questions that already have an answer.
