# SatQuery_AI Local Progress Report

Date: 2026-10-06

## Constraint Followed

This project pass used only the dataset already present in `dataset/`. No new dataset files were downloaded.

## Local Dataset Status

| Item | Count |
|---|---:|
| BigEarthNet train rows | 31,267 |
| BigEarthNet val rows | 1,442 |
| BigEarthNet test rows | 2,483 |
| Sentinel-2 images | 6,300 |
| Sentinel-1 images | 6,300 |
| CDVQA train rows | 9,043 |
| CDVQA test rows | 1,595 |
| CDVQA images | 1,936 |
| Router train rows | 500 |
| Router test rows | 100 |
| Spot-check PNGs | 12 |

## Implemented

- `src/data.py`: local dataset loaders and image helpers.
- `src/router.py`: no-download TF-IDF centroid router with task phrase rules.
- `src/tools.py`: dataset-backed baseline tools for VQA, captioning, grounding, change, and fusion.
- `src/agent.py`: router-to-tool agent wrapper.
- `scripts/smoke_test.py`: local dataset and agent sanity check.
- `scripts/train_router.py`: trains router to `checkpoints/router_model.json`.
- `scripts/evaluate_router.py`: evaluates router to `results/router.json`.
- `scripts/demo_cli.py`: command-line demo.
- `app.py`: local browser chatbot with sample prompts, image previews, and JSON API.
- `README.md`, `MODELS.md`, `.gitignore`, and `requirements.txt`.

## Router Result

Router evaluation on `dataset/router/router_test.jsonl`:

- Accuracy: 0.9600
- Macro-F1: 0.9596

The result is saved in `results/router.json`.

## Leakage Guard

The interactive baseline agent now uses BigEarthNet train/val rows and CDVQA train rows as its local knowledge source. Router evaluation uses the router test split only for scoring. Fusion refuses to expose ground-truth labels for patches marked as held-out test split.

## Remaining Work

- Add stronger trainable image/text models for VQA, captioning, grounding, change VQA, and fusion.
- Add honest held-out evaluation scripts for each component.
- Verify licenses and weight availability before using any pretrained remote-sensing model.


## December 11 update

No dataset downloads or modifications. CPU MobileNetV2 frozen scores and SAR statistics with ridge heads trained on 5,500 paired patches, threshold selection on 300 validation patches, independent scoring on 500 held-out patches. Results: S2 micro-F1 60.47%, macro-F1 31.20%, mAP 44.53%; S1 58.57%, 31.35%, 39.02%; fusion 60.83%, 33.21%, 47.22%. See landcover.json for country breakdown. This is an experimental land-cover baseline, not a generative VLM. Robust semantic change localization, free-text object grounding, precise VQA, and hidden ISRO data evaluation remain outstanding.

Change-QA adapted classifier: 73.61% overall (1,595 held-out questions); yes/no 82.33%, ratio 62.09%, class 39.29%. Pair-disjoint validation (82 of 823 training pairs); model uses frozen visual features and hashed question features. Language priors may contribute; no claim of semantic change localization.

Single-image adapted model: binary 64.8% (1,000 rows), MCQ 35.0% (500 rows), point-conditioned grounding mean IoU 57.11% and Acc@IoU>=0.5 65.71% (245 point-tagged held-out rows; excludes grounding queries without a point). Country/category breakdown: single_model.json. Free-text localization and generative caption evaluation remain outstanding.

Geospatial caution: sampled paired S2/S1 TIFFs have matching dimensions and patch IDs but different affine pixel sizes (60 m versus 10 m). Dataset files were left unchanged; paired feature-level evaluation follows dataset IDs and is not proof of geospatial registration. External pairs with conflicting transforms are rejected.

Change QA question-only comparison: 72.79% accuracy versus 73.61% visual+question accuracy. The modest 0.82 percentage-point improvement indicates substantial language bias; do not treat this as reliable operational change detection.
