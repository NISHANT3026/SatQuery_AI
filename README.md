# SatQuery_AI

SatQuery_AI is a local-first satellite imagery assistant for the existing dataset in this folder. It routes a natural-language query to one of five tools: visual QA, captioning, grounding, change VQA, or optical/SAR fusion.

This project is currently configured to use only the dataset already present under `dataset/`. Do not run the dataset build or download scripts unless you explicitly want to refresh the data.

## Repository contents and local data

The GitHub repository includes source, documentation, selected inference checkpoints, and evaluation summaries. The original datasets, upload files, virtual environment, generated previews, feature caches and image hash index are deliberately excluded. A clone requires a separately supplied copy of the existing local dataset in the layout below; it is not a standalone dataset distribution. No additional dataset download is required if you already have that copy.

## Current Data

Expected local files:

- `dataset/benv2_subset/train.jsonl`
- `dataset/benv2_subset/val.jsonl`
- `dataset/benv2_subset/test.jsonl`
- `dataset/benv2_subset/patches.csv`
- `dataset/benv2_subset/s2/*.tif`
- `dataset/benv2_subset/s1/*.tif`
- `dataset/cdvqa/cdvqa_train.jsonl`
- `dataset/cdvqa/cdvqa_test.jsonl`
- `dataset/cdvqa/images/*.png`
- `dataset/router/router_train.jsonl`
- `dataset/router/router_test.jsonl`

## Setup

From this folder:

```cmd
.venv\Scripts\activate.bat
```

If you need to recreate the environment:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

## Smoke Test

```cmd
python scripts\smoke_test.py
```

## Train And Evaluate Router

This baseline is a no-download TF-IDF centroid classifier. It is intentionally small so the local project works before any remote model work.

```cmd
python scripts\train_router.py
python scripts\evaluate_router.py
```

Outputs:

- `checkpoints/router_model.json`
- `results/router.json`

## Try The Agent

```cmd
python scripts\demo_cli.py --query "Describe this satellite image" --image dataset\benv2_subset\s2\SOME_PATCH.tif
```

For a change query, pass two CDVQA image paths:

```cmd
python scripts\demo_cli.py --query "What changed between these two images?" --image dataset\cdvqa\images\02457_1.png --image dataset\cdvqa\images\02457_2.png
```

## Run The Chatbot Web App

```cmd
python app.py
```

Then open:

```text
http://127.0.0.1:7860
```

The web app is a local chatbot. It lets you choose built-in examples, browse and paste image files, preview imagery, and ask questions that route to the correct baseline tool.

## View S1/S2 Images In Windows

The raw Sentinel files are multi-band `.tif` rasters, so Windows Photos may say the format is unsupported. Export normal PNG previews instead:

```cmd
python scripts\export_previews.py
```

Preview PNGs are written to:

- `previews\benv2_subset\s2`
- `previews\benv2_subset\s1`

## Notes

- This is an adapted CPU land-cover prototype, not a fully fine-tuned vision-language model.
- Runtime only uses local model weights and local assets.
- Test files are used only for evaluation, never training or tuning.


## Updated local inference and verification

- Run `python scripts\regression_test.py` to exercise the API and common chatbot errors.
- `python scripts\index_images.py` builds a SHA-256 index of existing images and previews without modifying the dataset.
- `python scripts\train_landcover.py --pilot`, then `python scripts\train_landcover.py` fit CPU multilabel heads; `python scripts\evaluate_landcover.py` evaluates on the held-out 500 patches.
- Known train/validation image annotations are explicitly marked as such. Unseen optical images receive experimental land-cover predictions, not inferred geolocation. Fusion uses actual inputs, and known mismatched sensor pairs are rejected. Change comparison includes pixel measurements and an experimental adapted question classifier for supported question types; exact known training annotations are identified explicitly. PDF support extracts searchable text, not OCR.
- Local-only: do not expose the HTTP development server to the internet. Uploads remain under uploads/ until manually removed; history is local to the browser.

- Change model: `python scripts\train_change.py` and `python scripts\evaluate_change.py` (pair-disjoint validation and held-out scoring).

- Single-image VQA and point-conditioned grounding: `python scripts\train_single.py`, then `python scripts\evaluate_single.py`; these use the frozen feature caches created by land-cover training/evaluation. Experimental answers are marked as predictions. Grounding requires a normalized point; free-text object localization is not implemented.

The local Three.js library is version 0.160.0 (MIT), bundled under static/ for offline operation. The Python runtime presently tested is 3.14.4; 3.12 is the original target and has not been verified with the pinned dependency set.
