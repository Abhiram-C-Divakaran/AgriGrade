# AgriGrade Trained Model Artifacts

Large model weights (`*.pt`, `*.pth`, `*.onnx`) are intentionally excluded from Git via `.gitignore` to keep the repository lightweight.

## Pre-Training Dataset Readiness Gate (Phase 3 Prerequisite)

Do **not** launch final production training for either checkpoint until the conservative Phase 3 dataset readiness gate passes:

```bash
python training/prepare_all_data.py
```

Proceed to model training only when the command exits `0` and prints `DATASET READY FOR TRAINING: YES` (confirming `>= 1,000` unique originals per freshness class, `>= 3,000` `apple` foreground masks, all 8 defect polygon minimums, `>= 200` held-out real-world phone photos, zero unresolved label/duplicate/ambiguous-annotation reviews, valid annotations, and zero cross-split leakage). Use `python training/defect_acquisition_plan.py` to track actual verified imported & polygon-annotated coverage vs conservative targets, and see [data/README.md](../data/README.md) and [data/manifests/verified_dataset_catalog.json](../data/manifests/verified_dataset_catalog.json) for licensed dataset acquisition, annotation batch packaging, and readiness report interpretation.

Once the dataset gate passes, run training and evaluation in order:

```bash
python training/train_freshness.py
python training/evaluate_freshness.py
python training/train_defects.py
python training/evaluate_defects.py
python training/validate_real_world.py --csv data/real_world_test/ground_truth.csv
```

## Expected Checkpoint Locations

Default paths loaded by [ml_backend/analyzer.py](../ml_backend/analyzer.py):

```text
models/
├── apple_freshness_best.pt   # EfficientNet-B0 4-class apple freshness classifier
└── apple_defects_best.pt     # YOLO11n-seg 9-class apple + defect segmentation model
```

You can override either path in a fresh installation using environment variables before starting `uvicorn`:

```powershell
$env:FRESHNESS_WEIGHTS_PATH="D:\weights\apple_freshness_best.pt"
$env:DEFECT_WEIGHTS_PATH="D:\weights\apple_defects_best.pt"
python -m uvicorn ml_backend.main:app --host 0.0.0.0 --port 8000
```

## Checkpoint Compatibility Contract

### 1. `apple_freshness_best.pt` (`apple-freshness-v1`)
- **Architecture:** `torchvision.models.efficientnet_b0` with linear head `classifier[1]` sized to `len(classes)`.
- **Required checkpoint keys:**
  - `state_dict`: PyTorch `state_dict`
  - `classes`: ordered list of 4 class names (`["decayed", "fresh", "overripe", "ripe"]`)
- **Saved metadata:** `architecture`, `input_size` (`[224, 224]`), `normalization` (ImageNet mean/std), `seed` (`42`), `best_epoch`, `best_val_accuracy`, `best_val_macro_f1`, `best_val_loss`, `split_counts`.
- **Reproduce:** `python training/train_freshness.py` (in a Python 3.10–3.12 virtualenv with `ml_backend/requirements.txt`).

### 2. `apple_defects_best.pt` (`apple-defects-v1`)
- **Architecture:** Ultralytics `yolo11n-seg.pt` fine-tuned at `imgsz=640`, `epochs=80`, `batch=16`, `patience=15`, `seed=42`.
- **Required class ID mapping** (must match [training/apple_defects.yaml](../training/apple_defects.yaml)):
  `0: apple`, `1: rot`, `2: mold`, `3: bruise`, `4: dark_spot`, `5: cut`, `6: crack`, `7: discoloration`, `8: pest_damage`.
- **Mandatory training gate & provenance:** `python training/train_defects.py` automatically verifies `prepare_all_data.py` (`DATASET READY FOR TRAINING: YES`, exiting `3` if blockers remain), copies `runs/apple_defects/weights/best.pt` to `models/apple_defects_best.pt`, and writes training configuration, dataset version, split counts, and checkpoint SHA-256 to `runs/apple_defects_training_report.json`.
- **Evaluation & visualizations:** `python training/evaluate_defects.py` evaluates the untouched `test` split (`box` and `segmentation` precision, recall, mAP50, mAP50-95, per-class metrics, confusion matrix, per-class TP/FP/FN summary, held-out test instance counts, class imbalance & sparse-class `<20` warnings, prediction visualization plots, dataset version, and checkpoint SHA-256 in `runs/apple_defects_eval.json`).
- **Real-world smartphone validation:** Once both checkpoints exist, `python training/validate_real_world.py --csv data/real_world_test/ground_truth.csv` records real-world sample counts, hardware/device metadata, mean/median/p95 inference latency (`ms`), per-class freshness & defect precision/recall, and common failure cases in `runs/real_world_validation_report.json`.
- **Dual-model inference output:** When both checkpoints load cleanly (`ai_ready: true`), `ml_backend/analyzer.py` returns freshness stage & confidence, detected defects with normalized `bbox` and `mask_polygon` segmentation masks, `apple_mask_polygon`, affected surface area, quality score, grade, and recommendation.

## Current Status & Held-Out Evaluation Metrics

| Artifact | Status | File Size & SHA-256 | Held-Out Test Metrics |
| --- | --- | --- | --- |
| `models/apple_freshness_best.pt` | **Trained & Evaluated Locally + Published as GitHub Prerelease Asset** (`model-apple-freshness-v0.1`; EfficientNet-B0, 15 epochs, seed 42, zero-leakage CC BY 4.0 corpus of `1,919` valid `>=128px` originals; best epoch 14) | `16,349,573` bytes (`15.59 MiB`)<br>SHA-256: `729783e6e0c87fda8c5e971bdcb7044efec2bbfdf4a2fc1845cf5ba239902a97` | **208 unseen held-out test images** (`runs/apple_freshness_eval.json`, `runs/apple_freshness_training.json`):<br>Accuracy: **88.46%** (`0.8846`), Macro Precision: **0.8748**, Macro Recall: **0.8776**, Macro F1: **0.8754**, Weighted F1: **0.8850**<br>Per-class F1: `decayed` **0.9091** (n=67), `fresh` **0.8909** (n=57), `ripe` **0.8780** (n=59), `overripe` **0.8235** (n=25) (best val epoch 14: acc `0.9121`, macro-F1 `0.9005`) |
| `models/apple_defects_best.pt` | **Not yet trained — Blocked at Readiness Gate** (`0` human polygon annotations across all 9 required classes; `prepare_all_data.py` exits `3`) | N/A | Run `python training/evaluate_defects.py` only after real human polygon annotation passes `prepare_all_data.py` and `train_defects.py` completes (`runs/apple_defects_eval.json`) |

The FastAPI service intentionally reports `ai_ready: false` (HTTP `503`, `ML_PARTIALLY_LOADED` when only the freshness model is loaded) until **both** checkpoints exist and load cleanly.

## Artifact Distribution & Download Instructions (Fresh Installations)

Large `.pt` weights are never committed directly to Git. Reproducible model artifacts are distributed via **GitHub Releases** alongside `runs/apple_freshness_training.json`, `runs/apple_freshness_eval.json`, and `.sha256` checksum files:

### Download `apple_freshness_best.pt` (`model-apple-freshness-v0.1`)

- **Release URL:** `https://github.com/Abhiram-C-Divakaran/AgriGrade/releases/tag/model-apple-freshness-v0.1`
- **Direct asset URL:** `https://github.com/Abhiram-C-Divakaran/AgriGrade/releases/download/model-apple-freshness-v0.1/apple_freshness_best.pt`
- **Dataset version:** `apple-dataset-v0.1` (`1,919` valid originals: `1,472` train / `239` val / `208` test; `carlosripeness` + `agmlsultana`, CC BY 4.0)
- **Expected SHA-256:** `729783e6e0c87fda8c5e971bdcb7044efec2bbfdf4a2fc1845cf5ba239902a97`

```bash
# Linux / macOS
mkdir -p models
curl -fL "https://github.com/Abhiram-C-Divakaran/AgriGrade/releases/download/model-apple-freshness-v0.1/apple_freshness_best.pt" -o models/apple_freshness_best.pt
echo "729783e6e0c87fda8c5e971bdcb7044efec2bbfdf4a2fc1845cf5ba239902a97  models/apple_freshness_best.pt" | sha256sum -c -
```

```powershell
# Windows PowerShell
New-Item -ItemType Directory -Force -Path models | Out-Null
Invoke-WebRequest -Uri "https://github.com/Abhiram-C-Divakaran/AgriGrade/releases/download/model-apple-freshness-v0.1/apple_freshness_best.pt" -OutFile "models/apple_freshness_best.pt"
(Get-FileHash "models/apple_freshness_best.pt" -Algorithm SHA256).Hash.ToLower() -eq "729783e6e0c87fda8c5e971bdcb7044efec2bbfdf4a2fc1845cf5ba239902a97"
```

> **Important Scope Limitation:** `model-apple-freshness-v0.1` is a Phase 7 baseline trained on `1,919` valid CC BY 4.0 originals (still below the 1,000-image-per-class production target and not yet validated on 200+ unseen smartphone photos). Full custom Apple ML grading (`/api/analyze`) remains unavailable (`503`) until `models/apple_defects_best.pt` is also trained on human-verified 9-class polygon annotations.
