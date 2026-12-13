# GraphRAG indexing of the three novels on Kaggle

Goal: build one GraphRAG index for each of the three novels
(`Novel-25646`, `Novel-4128`, `Novel-47558`), with the same settings,
in the safest and fastest way, without wasting GPU hours.

You run everything in your existing Kaggle notebook (GPU T4 x2, Internet On,
laptop on). You only paste a few cells. Your servers and notebook setup stay as they are.

---

## 1. What the code does for you

| Problem you had | What the code does now |
|---|---|
| The server hung for 4 hours and nobody noticed | A watchdog watches the GraphRAG log. After 30 minutes without any activity it stops GraphRAG, restarts both model servers and continues from the cache. |
| Two chunks failed and GraphRAG silently skipped them | After every run the log is checked for `ERROR` lines. If there are any, GraphRAG runs again; finished model calls come from the cache, so only the failed ones are repeated. `DONE.txt` is written only when the last run had no errors. |
| A hung request waited 30+ minutes | `settings.yaml`: `timeout: 300` and `max_retries: 2`, so a hung request fails after about 15 minutes. (Tested: this does not invalidate an existing cache.) |
| The session could end before the work was saved | `--max-hours` stops cleanly and keeps the cache. The queue passes the time that is left to each document. |
| Your saved cache (26 chunks) would be wasted | `--cache-from` puts it into each new run folder. (Tested: a cache from the combined run is reused by the per-document runs.) |
| One long, risky run | Three separate indexes, one per novel, run one after another by `common/run_queue.py`. A finished novel is never repeated. |

Index folders: `outputs/graphrag/novel/clean__<document>/`
(for example `clean__Novel-25646`). Order: Novel-25646, Novel-4128, Novel-47558.

---

## 2. Do this once on your PC (VS Code)

1. Unzip `graphrag_indexing_update.zip` over your project folder
   (`KG-RAG-Benchmark`). Say yes to replacing files. It contains:
   `common/config.yaml`, `common/data_loader.py`, `common/utils.py`,
   `common/check_config.py`, `common/run_queue.py`,
   `graphrag_pipeline/index.py`, `graphrag_pipeline/query.py`,
   `graphrag_pipeline/settings.yaml`, `graphrag_pipeline/requirements.txt`,
   `requirements.txt`, `.gitignore`, and this README.
2. Check the config (needs `pip install pyyaml pandas requests` on your PC):
   ```
   python common/check_config.py
   ```
   It must end with `OK: config.yaml passed all checks`.
3. Push to GitHub, because the Kaggle notebook clones from there:
   ```
   git add -A
   git commit -m "GraphRAG indexing: queue, watchdog, retries, cache restore"
   git push
   ```
4. Keep your laptop awake while Kaggle runs: Windows Settings, System, Power:
   screen and sleep = **Never** when plugged in; lid close = **Do nothing**;
   turn off Chrome memory saver for kaggle.com. Keep the Kaggle tab open.
   (Your earlier 4-hour stall happened while you were probably away.)

## 3. Upload your saved cache (once)

You have `cache_clean__3docs-d7f42c.zip` (80 KB, sha256 `68f4301d...81aa`).
In your Kaggle notebook: **Add Input**, upload it as a new dataset (private),
for example named `graphrag-cache`. Afterwards run `!find /kaggle/input -name "*.zip"`
in a cell and copy the exact path it prints. You need it in cell 5.

---

## 4. The cells to paste in your Kaggle notebook

Start a **GPU T4 x2** session with **Internet On**. Run the cells in order.
Cells 1 to 3 are the same as your current setup; keep yours if they already do this.

**Cell 1: code and packages**
```python
REPO = "https://github.com/Shawn-das/KG-RAG-Benchmark.git"
!git clone $REPO /kaggle/working/KG-RAG-Benchmark 2>/dev/null || git -C /kaggle/working/KG-RAG-Benchmark pull
%cd /kaggle/working/KG-RAG-Benchmark
!pip install -q -r requirements.txt -r graphrag_pipeline/requirements.txt
```

**Cell 2: check the data and settings**
```python
!python common/check_config.py
!python common/data_loader.py
```
You should see 3 documents and 283 questions.

**Cell 3: start the two servers** (the first time this downloads the models)
```python
!python common/llm_server.py
!python common/embed_server.py
```
Wait for `OK: LLM server ready` and `OK: embedding server ready`.

**Cell 4: show the plan**
```python
!python common/run_queue.py --dry-run
```
It lists the three novels as `pending` (or `done`).

**Cell 5: index all three, one after another** (this is the long cell)
```python
CACHE = "/kaggle/input/graphrag-cache/cache_clean__3docs-d7f42c.zip"   # path from step 3
!python common/run_queue.py --max-hours 10 --cache-from $CACHE
```
- `--max-hours 10` is the budget of this session (Kaggle stops at 12 hours).
- If the session ends or the budget runs out, nothing is lost: run cells 1 to 5 again
  in a new session; finished novels are skipped and the unfinished one continues.
- Do not change `settings.yaml` or `config.yaml` between runs (the cache would no longer match).

**Cell 6: save the results** (run it as soon as cell 5 finishes, or if it stops)
```python
import os, shutil, json
base = "/kaggle/working/KG-RAG-Benchmark"
docs = ["Novel-25646", "Novel-4128", "Novel-47558"]
for doc in docs:
    run = f"clean__{doc}"
    folder = f"{base}/outputs/graphrag/novel/{run}"
    done = os.path.exists(f"{folder}/DONE.txt")
    info = f"{base}/results/graphrag/novel_{run}_info.json"
    line = f"{doc}: {'DONE' if done else 'not finished'}"
    if os.path.exists(info):
        i = json.load(open(info))["info"]
        line += f"  | {i['index_seconds'] / 3600:.2f} h, attempts={len(i['attempts'])}, log_errors={i['log_errors']}, counts={i['counts']}"
    print(line)
    if done:
        shutil.make_archive(f"/kaggle/working/index_{run}", "zip", f"{base}/outputs/graphrag/novel", run)
    else:   # keep the cache of an unfinished novel
        shutil.make_archive(f"/kaggle/working/cache_{run}", "zip", folder, "cache") if os.path.isdir(f"{folder}/cache") else None
shutil.make_archive("/kaggle/working/results_graphrag", "zip", base, "results/graphrag")
for f in sorted(os.listdir("/kaggle/working")):
    if f.endswith(".zip"):
        print(f, round(os.path.getsize("/kaggle/working/" + f) / 1e6, 2), "MB")
```
Then download every `index_*.zip` (and `results_graphrag.zip`, and any `cache_*.zip`)
with the download button in your file panel, **before** you shut the session down.
Keep them: you will need them for the questions and later for the poisoned runs.

---

## 5. While it runs

Open `outputs/graphrag/novel/clean__<document>/logs/indexing-engine.log` in the file panel
and look at the end. Normal:

- `extract graph progress: n/N` going up. Early chunks of your previous run took about a minute each.
  When the cache is restored the first chunks jump by in seconds.
- later `summarize descriptions`, `community reports` and `generate embeddings` steps.

What the code prints on its own:

| Message | Meaning | What you do |
|---|---|---|
| `Restored the cache: N files` | The saved cache was put into this novel's folder | nothing |
| `Attempt 1: ok ...` then `OK: GraphRAG index built` | The novel is finished | nothing |
| `GraphRAG finished, but its log has N ERROR line(s)` and `Trying again` | Some chunks failed; they are repeated automatically | nothing |
| `STALLED: no log activity` and `Restarting the model servers` | The server hung; it is restarted (about 2 minutes) and the run continues | nothing, unless it happens again and again |
| `STOPPED: the ... time limit was reached` | Budget used up, cache kept | run cells 1 to 5 in a new session |
| `STOPPED: still not clean after 3 attempts` | Errors keep coming back | send me the last 30 lines of the log |
| `FAILED: ... server is not responding` | Servers are not running | run cell 3 again, then cell 5 |

You do not need to watch it all the time, but keep the laptop awake and the tab open.

## 6. After the three novels are done

- In cell 6's output each novel should say `DONE`, `log_errors=0`.
- Counts are only a sanity check (a good index has entities, relationships,
  communities and reports; one report fewer than communities is normal, your first Novel-4128 index had 60 communities and 59 reports).
- Shut the session down with the power button so it stops using your weekly quota.

The old combined run folder `clean__3docs-d7f42c` is no longer needed; its cache was reused.

Questions (`query.py`) come next and are a separate step:
`python graphrag_pipeline/query.py --document Novel-25646 --limit 3` for a test.

## 7. Time and GPU hours (honest numbers)

- Your account has about 20 GPU hours left this week.
- I cannot give a reliable total. My earlier estimate (about 11 hours for all three) came from one run of
  Novel-4128 and looks too high: your last run did the first 22 chunks in about 21 minutes while the server was healthy.
  Read the first novel's `index_seconds` in cell 6 and you will know the real speed for the others.
- Rough expectation: a few hours in total if the server stays healthy. The `--max-hours 10` budget leaves 10 hours
  of quota for the questions.
- A stall costs at most about 30 minutes of waiting plus 2 minutes of restart; it is no longer an overnight loss.

## 8. If something goes wrong

| Problem | Fix |
|---|---|
| `python common/check_config.py` fails | Read its message; usually a typo in `config.yaml` |
| `FAILED: settings.yaml and common/config.yaml do not match` | Make the two values equal (never change only one) |
| The notebook says a file is missing after `git pull` | You forgot step 2.3 (git push) |
| The restart of the servers fails | Run cell 3 by hand, then run cell 5 again |
| You want to rebuild one novel from nothing | `!python graphrag_pipeline/index.py --document Novel-4128 --force` (this deletes its cache) |
| You want to index one novel only | `!python graphrag_pipeline/index.py --document Novel-4128 --max-hours 5` |

Exit codes of `index.py`: 0 finished, 3 time limit (run again), 4 finished with errors,
5 server stalled, 1 any other failure.

## 9. What was tested and what was not

Tested on a stand-in model server (no GPU here): index of each novel; the full three-novel queue;
restoring a cache from a zip and from the old combined run (each novel then needed 1 new model call instead of dozens);
a stopped run continuing from its cache; the time limit (exit code 3, then continuing); failed requests being retried;
a hung server being detected, restarted and continued; the log reader on your real 5-hour log (it finds the 6 error lines
from chunks 24 and 25 that the old script ignored).

Not tested: the real Ollama servers and real timing; the real server restart command on Kaggle
(`pkill -f "ollama serve"` followed by `llm_server.py` and `embed_server.py`); the paste cells in your notebook;
whether Kaggle's dataset upload path matches the one in cell 5 (use the `find` command to check).
