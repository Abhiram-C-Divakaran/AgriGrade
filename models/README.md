# AgriGrade Trained Model Artifacts

Large model weights (`*.pt`, `*.pth`, `*.onnx`) are intentionally excluded from Git via `.gitignore` to keep the repository lightweight.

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
- **Reproduce:** `python training/train_defects.py` (automatically copies `runs/apple_defects/weights/best.pt` to `models/apple_defects_best.pt`).

## Current Status & Held-Out Evaluation Metrics

| Artifact | Status | File Size & SHA-256 | Held-Out Test Metrics |
| --- | --- | --- | --- |
| `models/apple_freshness_best.pt` | **Trained & Evaluated Locally** (gitignored; EfficientNet-B0, 15 epochs, seed 42, CC BY 4.0 corpus of 1,863 unique apples) | `16,349,381` bytes (`15.6 MB`)<br>SHA-256: `eb88d031660e8fc04f966a5ea82eb3c5b9e53a4efc55e1a215ba597a7444e58b` | **305 unseen test images** (`runs/apple_freshness_eval.json`):<br>Accuracy: **79.67%** (`0.7967`), Macro F1: **0.7683**, Weighted F1: **0.7887**<br>Per-class F1: `ripe` **0.8632**, `decayed` **0.8439**, `fresh` **0.7949**, `overripe` **0.5714** (best val epoch 15: acc `0.8594`, macro-F1 `0.8434`) |
| `models/apple_defects_best.pt` | **Not yet trained** (no public open-license dataset supplies polygon masks for all 9 required defect classes) | N/A | Run `python training/evaluate_defects.py` after training (`runs/apple_defects_eval.json`) |

The FastAPI service intentionally reports `ai_ready: false` (HTTP `503`, `ML_PARTIALLY_LOADED` when only the freshness model is loaded) until **both** checkpoints exist and load cleanly.

## Artifact Distribution Guidelines (Fresh Installations)

- Store trained `.pt` checkpoints in **GitHub Releases** (attached as release assets), **Hugging Face Hub**, or institutional cloud storage alongside their `runs/*eval*.json` reports and dataset manifest CSVs.
- Record SHA-256 checksums for released checkpoints so evaluators can verify integrity before starting the FastAPI service.
