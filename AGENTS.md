# AGENTS.md — SatQuery_AI (SIH 2026, Problem Statement 26167)

Handoff file for any coding agent (Codex) working in this repository.
Read ALL of it before writing code.

**Current situation:** the dataset was built and verified on another laptop.
**This laptop has only the build scripts, not the data.** Your first job is to
rebuild the data here with those scripts (a small dev build first, then the full
build), then do the model, agent, evaluation and demo phases (section 8).

---

## 1. Project in one paragraph

SatQuery_AI is a natural-language assistant for satellite imagery. A user asks a
question in plain English about an image (or a before/after pair). An **agent
router** decides which tool to call, and the tool answers:

| Router label | Tool | Input |
|---|---|---|
| `vqa` | single-image visual question answering (yes/no, MCQ, count, area) | one optical image |
| `caption` | scene captioning | one optical image |
| `grounding` | return a bounding box for a described object/class | one optical image |
| `change` | change detection / change-VQA | two images, same place, two dates |
| `fusion` | land-cover reasoning that needs SAR, or optical + SAR together | Sentinel-1 + Sentinel-2 |

## 2. Requirements from the problem brief (as understood by the team)

If anything here conflicts with the official SIH 26167 brief, the brief wins:
ask the user before acting on the conflict.

- At least one component must be **fine-tuned or otherwise adapted** on
  BigEarthNet.txt or other open data. A LoRA adapter or a small trained head on a
  frozen pretrained model is the intended approach. No training from scratch.
- The system must support **captioning or grounding** (we have data for both).
- Must handle **optical + SAR** and **bi-temporal change** questions.
- Final evaluation uses a **hidden ISRO test set** with **Cartosat-2S (high-res
  optical) and RISAT (SAR)** imagery that no public model has seen. Our training
  data is Sentinel-1/2 at 10 m. Design for this domain gap (section 9).
- "Perfect accuracy" is not a goal. Honest held-out scores and a clear failure
  analysis are the goal.

## 3. Environment (Windows)

- OS: Windows, shell is **cmd.exe**. Give cmd commands (not bash/PowerShell)
  unless asked.
- Hardware, Python version and disk space on THIS laptop are unknown.
  Check first: `nvidia-smi`, `wmic memorychip get capacity`, `py --list`,
  `dir C:\` (free space). Need ~15 GB free for the full data build.
- Use **Python 3.12** for everything (ML libraries may not support 3.14):
  `winget install Python.Python.3.12`, then
  `py -3.12 -m venv .venv` and `.venv\Scripts\activate.bat`.
- Data scripts need `pip install -r requirements-data.txt`.
  Note: `tacoreader` must be `<1` (version 2.x cannot read the `.tortilla` format).
- If there is no suitable local GPU, plan training on Google Colab / Kaggle and
  keep local work to data, router, agent and demo.

## 4. Repository contents on this laptop

```
SatQuery_AI/
  AGENTS.md              this file
  requirements-data.txt  packages for the data scripts
  .gitignore             keeps dataset/, venvs, checkpoints, parquet out of git
  build_dataset.py       BigEarthNet optical+SAR subset + QA rows (resumable)
  build_cdvqa.py         CDVQA change-VQA pairs (streams archive, saves only needed images)
  build_router.py        router queries (works even with no other data)
  spot_check.py          renders random samples to PNG for a visual check
```

All scripts are seeded (42), print progress, and are safe to rerun.

## 5. Data setup on this laptop (Phase D — do this first)

### Step D1 — BigEarthNet.txt (text only, user action required)
The Hugging Face dataset `BIFOLD-BigEarthNetv2-0/BigEarthNet.txt` is **gated**.
**Ask the user to:** log in at huggingface.co, open
https://huggingface.co/datasets/BIFOLD-BigEarthNetv2-0/BigEarthNet.txt,
accept the access terms, create a read token, then run `hf auth login`.
Then list the files and sizes first (do not download blindly):

```cmd
python -c "from huggingface_hub import HfApi; i=HfApi().dataset_info('BIFOLD-BigEarthNetv2-0/BigEarthNet.txt', files_metadata=True); [print(f'{(s.size or 0)/1e9:7.3f} GB  {s.rfilename}') for s in i.siblings]"
```

Download only the parquet file(s) that contain the QA table into
`dataset\bigearthnet_txt\`. Expected table: 9,553,962 rows, 13 columns
`ID, s1_name, patch_id, input, output, type, category, split, latitude,
longitude, country, season, climate_zone`. Verify this before continuing.
`build_dataset.py --parquet` accepts a file or a folder of parquet files.

### Step D2 — Dev build (small, to get code working fast)

```cmd
python build_dataset.py --parquet dataset\bigearthnet_txt --dry-run --n-train 300 --n-val 50 --n-test 100
python build_dataset.py --parquet dataset\bigearthnet_txt --n-train 300 --n-val 50 --n-test 100
python build_router.py
python spot_check.py
```

About 450 patches, ~150 MB. Use this to write and test all loaders, training
loops and evaluation code before the full build.

CDVQA dev build: `python build_cdvqa.py --max-pairs 100`. Warning: the images
are inside a 6.1 GB `.tar.gz` and CDVQA sits near the end, so even a small build
streams ~6 GB over the network (~20 min at 5 MB/s). Only needed images are saved.
Ask the user before running it.

### Step D3 — Full build (before final training and evaluation)

```cmd
python build_dataset.py --parquet dataset\bigearthnet_txt
python build_cdvqa.py
python build_router.py
python spot_check.py
```

Full BigEarthNet build downloads ~2 GB (~6,300 patches) via byte-range requests,
1–2 hours, resumable (just rerun if it stops; it retries failed patches).
Rerun `build_router.py` after the full build so it picks up real questions.
The old laptop also had a 1,000-patch pilot set; it is optional and is skipped
automatically when `dataset/selected_1000_agriculture.csv` is absent.

### Step D4 — Verify
Open `dataset\spot_check\*.png`: answers should match images, red boxes should
sit on the named class, optical and SAR should line up, CDVQA before/after should
show the same place. Report counts per split to the user.

**After the data exists, never modify or regenerate anything under `dataset/`
unless the user asks.**

## 6. Datasets — schemas and statistics (from the verified build on the old laptop)

Numbers below include the 1,000-patch pilot set. Without it, train is about
5,500 patches / ~27,300 rows; val and test are the same.

### 6.1 BigEarthNet subset — `dataset/benv2_subset/{train,val,test}.jsonl`

```json
{"id": "ben_123", "patch_id": "S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57",
 "source": "geobench" | "pilot",
 "s2_path": "dataset/benv2_subset/s2/<patch_id>.tif",
 "s1_path": "dataset/benv2_subset/s1/<patch_id>.tif" | null,
 "task": "binary" | "mcq" | "captioning" | "bounding box",
 "category": "presence|area|count|adjacency|point|reference|season|climate zone|country|relative pos|None",
 "question": "...", "answer": "...", "country": "...", "season": "..."}
```

| Split | Rows | Patches | Countries |
|---|---|---|---|
| train | 31,267 | 6,500 (5,500 GEO-Bench + 1,000 pilot) | Austria, Serbia, Lithuania, Portugal, Finland, Ireland, Kosovo |
| val | 1,442 | 300 | same 7 countries |
| test | 2,483 | 500 | **Belgium, Switzerland, Luxembourg (never in train)** |

- Per patch: 1 caption, 1 yes + 1 no binary question, 1 MCQ, 1 bounding box
  (missing for some patches). Binary answers are exactly 50/50.
- MCQ answers are a single letter (`a`–`d`); options are inside the question.
- **Bounding box format:** `"[x1 y1, x2 y2]"`, normalised 0–1, x = column
  (left→right), y = row (top→bottom). Verified: the `<point>(x, y)</point>` in the
  question falls inside the answer box.
- Questions can contain tags like `<point>(0.08, 0.83)</point>` and `<ref>...</ref>`.
- Captions in BigEarthNet.txt are template-generated text.

### 6.2 Images (BigEarthNet subset)

- **S2 optical:** 12 bands, 120x120, order B01, B02, B03, B04, B05, B06, B07, B08,
  B8A, B09, B11, B12. RGB = bands 4, 3, 2 (1-indexed in rasterio); verified natural
  colour. Normalise with per-band statistics computed on train (or the model's own
  preprocessing).
- **S1 SAR:** 2 bands (VV, VH), 120x120, co-registered with S2 (verified).
- `patches.csv`: `patch_id, our_split, country, season, lat, lon, labels`;
  `labels` is a `"; "`-separated multi-label list of BigEarthNet land-cover classes.
  Target for the fusion classifier (Phase 4).
- Source: GEO-Bench-2 `aialliance/benv2` on Hugging Face, one 9.1 GB `.tortilla`
  file; the script downloads only selected samples by byte range.

### 6.3 CDVQA — `dataset/cdvqa/cdvqa_{train,test}.jsonl`

```json
{"id": "cdvqa_0", "pair_id": "07308", "source": "cdvqa",
 "image_t1": "dataset/cdvqa/images/07308_1.png",
 "image_t2": "dataset/cdvqa/images/07308_2.png",
 "task": "change_vqa", "question": "...", "answer": "..."}
```

Full build: train 9,043 rows / 823 pairs, test 1,595 rows / 145 pairs, yes/no
50/50 plus class answers (`buildings`, `low_vegetation`, `trees`, `water`,
`nonvegetated ground surface`, `playgrounds`) and ratio buckets (`0`, `0_to_10`,
… `90_to_100`). High-res aerial RGB PNGs. Split by pair, no leakage. Source:
TEOChatlas `eval/CDVQA.json` (CDVQA's original test portion, 968 pairs).

### 6.4 Router — `dataset/router/router_{train,test}.jsonl`

```json
{"query": "Hey, provide an overview of this area.", "label": "caption", "source": "dataset" | "template"}
```

Train 500 (100 per label), test 100 (20 per label). Half real dataset questions,
half templated user-style queries (`fusion` is 100% templated). Test templates
never appear in train; no query is in both splits.

## 7. Rules for the agent

1. **No test leakage.** Never train, tune, or select checkpoints on any `test`
   file. Tune on `val.jsonl`; for CDVQA and router, carve validation out of train
   (by `pair_id` / seed 42).
2. **Ask before any download > 2 GB** and before running `build_cdvqa.py`.
3. **Windows cmd** commands. Long Python goes in `.py` files, not `python -c`.
   Avoid `*` globs in commands the user must paste; use `Path.iterdir()` in code.
4. Scripts must be **resumable** and **seeded** (42) with clear progress output.
5. Every trained component needs: training script, checkpoint path, evaluation
   script, results in `results/<component>.json`.
6. Report scores honestly with per-task, per-category and per-country breakdowns.
7. Verify licence and weight availability of every pretrained model before using
   it; record them in `MODELS.md`.
8. Small, working, end-to-end beats large and unfinished.
9. Develop on the dev build; run final training/evaluation on the full build.
10. Commit to git after each phase (`dataset/` and checkpoints are git-ignored).

## 8. Roadmap (in order; confirm with the user at each checkpoint)

### Phase D — Data (section 5). Checkpoint: counts + spot-check approved.

### Phase 0 — Setup
- `src/` package, `results/`, `checkpoints/`, `MODELS.md`, `requirements.txt`,
  `README.md` (how to run everything).
- `src/data.py`: loaders for all JSONL datasets + image loading (S2 RGB, S2 all
  bands, S1, CDVQA PNG) with a smoke test.
- Checkpoint: propose a concrete model for each phase based on the hardware.

### Phase 1 — Router (quick win)
- Baseline TF-IDF + logistic regression; then a small sentence-transformer if
  baseline < ~95%. Metrics on `router_test.jsonl`: accuracy, macro-F1, confusion matrix.

### Phase 2 — Single-image VQA / captioning / grounding
- Zero-shot baseline of the chosen VLM on `test.jsonl`.
- **LoRA adapter** fine-tuned on `train.jsonl` (satisfies the BigEarthNet.txt
  fine-tuning requirement); tune on `val.jsonl`. Pilot run on a small subset first.
- Metrics: binary accuracy, MCQ accuracy, caption BLEU-4 / METEOR / ROUGE-L /
  CIDEr, grounding mean IoU and Acc@IoU≥0.5. Zero-shot vs fine-tuned.

### Phase 3 — Change VQA
- Zero-shot change model on `cdvqa_test.jsonl`, then light adaptation on train.
- Metrics: overall accuracy, yes/no accuracy, accuracy per answer type.

### Phase 4 — Optical + SAR fusion
- Multi-label land-cover classification on `patches.csv` labels with a frozen
  pretrained S1+S2 encoder + small head.
- **Key deliverable: ablation** S2-only vs S1-only vs S1+S2 on test
  (micro/macro F1, mAP).
- Expose as a tool answering presence questions from predicted labels.

### Phase 5 — Agent integration
- `src/agent.py`: `answer(query, image_paths)` → router → tool → answer.
- Graceful handling of missing inputs (change query with one image → ask for the
  second; fusion without SAR → optical fallback with a warning).

### Phase 6 — Demo
- Gradio or Streamlit: upload image(s), ask a question, show routed tool, answer,
  and drawn boxes for grounding.

### Phase 7 — Evaluation report
- `results/REPORT.md`: all metrics, zero-shot vs adapted, per-country breakdown,
  example successes and failures with images, known limitations.

## 9. Model candidates (from earlier research — NOT tested, verify first)

| Task | Candidates |
|---|---|
| VQA, captioning, grounding | GeoChat, EarthDial, LHRS-Bot-Nova (remote-sensing VLMs) |
| Change VQA | ChangeChat |
| Optical + SAR fusion | CROMA (pretrained S1+S2 encoder) |
| Image-text retrieval (optional) | RemoteCLIP |
| Router | TF-IDF + logistic regression, then small sentence-transformer |

ChangeChat, EarthDial and LHRS-Bot-Nova were found in searches; GeoChat, CROMA
and RemoteCLIP are from background knowledge and must be verified. If hardware
is too small for 7B VLMs, propose 4-bit quantised inference, Colab/Kaggle, or
smaller VLMs, and explain the trade-off.

## 10. Known limitations and risks (tell the judges)

- **Domain gap:** Sentinel 10 m training data vs Cartosat-2S / RISAT test data.
  Keep RGB-only code paths, resize-robust preprocessing, use high-res CDVQA images
  as a proxy, and state clearly what was not tested.
- **CDVQA is small** (823 training pairs). If change scores are weak, extend with
  TEOChatlas S2Looking / xBD data (images in a 13.9 GB tar.gz; ask first).
- **Fusion router queries are all templated**; ask the user for 10–20 real ones.
- Training data covers 10 European countries only.

## 11. First message to the user when you start

Summarise this file in 5 lines, run the hardware/Python/disk checks, then walk the
user through Step D1 (Hugging Face access). Do not write training code until the
dev build exists and the user approves the model plan.
