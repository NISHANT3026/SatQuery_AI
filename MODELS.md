# Model Notes

The original retrieval baseline did not use pretrained weights; the updated visual and change classifiers use local MobileNetV2 weights.

## Implemented Baselines

| Component | Model | Source | License/weights |
|---|---|---|---|
| Router | Local TF-IDF centroid classifier | Implemented in `src/router.py` | No external weights |
| VQA/caption/grounding/change/fusion tools | Dataset-backed retrieval and metadata baselines | Implemented in `src/tools.py` | No external weights |

## Future Candidates To Verify Before Use

The following are candidates mentioned in `AGENTS.md`, but they are not used by the current local baseline and must be verified before downloading weights or depending on licenses:

- GeoChat
- EarthDial
- LHRS-Bot-Nova
- ChangeChat
- CROMA
- RemoteCLIP

Because this laptop appears to have Intel integrated graphics rather than an NVIDIA CUDA GPU, large VLM fine-tuning should be planned for Colab/Kaggle or another GPU machine.


## Adapted CPU visual model

MobileNetV2-12 from https://huggingface.co/onnxmodelzoo/mobilenetv2-12 (Apache-2.0; 14 MB; verified SHA256 c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5). Frozen ImageNet scores are used as features; a ridge multilabel head is fitted using local training patches. SAR uses intensity and texture statistics. Fusion concatenates both representations. This is not CROMA or a generative VLM. Thresholds selected on validation only.

Change QA: frozen MobileNetV2 scores from both dates and their difference, pixel-difference statistics and hashed question features; ridge answer classifier. Validation carved by pair from training; no test fitting.

Single-image VQA and point-conditioned grounding: frozen MobileNetV2 scores + hashed question features + point coordinates, ridge classification/regression. GEO-Bench paired subset only; validation-selected regularization. Grounding evaluation includes only questions with explicit valid point tags (245 held-out rows).
