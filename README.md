# AgriGrade AI

AgriGrade is a fruit and vegetable quality-grading web application with a React/Vite frontend, an Express/TypeScript API server, local inspection history and dashboard analytics, and a Python FastAPI ML inference service combining an EfficientNet-B0 freshness classifier with a YOLO11 defect segmentation model.

## AI/ML Architecture

```text
Browser (React + Vite)
  ├── /grade      -> Upload or capture produce image, view quality report
  ├── /history    -> Persistent inspection history (localStorage), filters, CSV export
  └── /dashboard  -> Real-time grade, 7-day volume/score, and defect analytics
        │
        ▼
Express API (/api/health, /api/analyze)
  ├── ANALYSIS_PROVIDER=gemini
  │     └── Google Gemini Vision (gemini-2.5-flash) -> validated JSON quality report
  │
  └── ANALYSIS_PROVIDER=ml
        └── Python FastAPI ML Service (ml_backend/main.py)
              ├── Image validation (MIME, size <= 10 MB, PIL decode & integrity check)
              ├── Produce check (Apple only for trained ML pipeline)
              ├── EfficientNet-B0 freshness classifier (models/apple_freshness_best.pt)
              ├── YOLO11 segmentation defect detector (models/apple_defects_best.pt)
              │     └── Relative affected surface area = union(defect masks ∩ apple mask) / apple mask
              └── Explainable quality scoring engine (ml_backend/scoring.py)
```

### Quality Scoring & Grade Thresholds

| Score Range | Grade | Recommendation |
| --- | --- | --- |
| 90 – 100 | **A** | Premium retail |
| 75 – 89 | **B** | Normal retail |
| 55 – 74 | **C** | Processing or quick sale |
| 30 – 54 | **D** | Poor quality; avoid normal retail |
| 0 – 29 | **Reject** | Reject for normal retail |

Hard safety rules cap quality scores for severe decay regardless of minor defect totals:
- `mold >= 5%` or `rot >= 10%` → capped at `<= 54` (Grade D or lower)
- `mold >= 15%`, `rot >= 30%`, `severe_area >= 40%`, or `freshness == decayed` → capped at `<= 29` (Reject)
- `freshness == overripe` → capped at `<= 74` (Grade C or lower)

## Supported Produce Types

- **Gemini provider (`ANALYSIS_PROVIDER=gemini`):** Supports all produce types listed in the UI (`Apple`, `Banana`, `Mango`, `Tomato`, `Orange`, `Potato`, `Onion`, `Guava`, `Pomegranate`, `Capsicum`, `Other`).
- **Custom ML provider (`ANALYSIS_PROVIDER=ml`):** Currently supports **Apple only**. Requests for other produce types return HTTP `422` clearly explaining that trained models are only available for Apple.

## Required Model Files

Trained model weights are intentionally **not committed to Git**. Place both trained checkpoints in `models/` before enabling `ANALYSIS_PROVIDER=ml`:

```text
models/
├── apple_freshness_best.pt   # EfficientNet-B0 checkpoint with 'state_dict' and 'classes'
└── apple_defects_best.pt     # YOLO11 segmentation checkpoint ('apple' + 8 defect classes)
```

## Model Readiness Behavior

- Models are loaded once at service startup (or when a weight file appears/changes) and cached in memory rather than reloaded per request.
- The pipeline reports `ai_ready: true` (HTTP `200`) **only** when **both** `apple_freshness_best.pt` and `apple_defects_best.pt` are loaded cleanly.
- A partially loaded pipeline (e.g., freshness loaded but defect weights missing) reports `ai_ready: false` (HTTP `503`).
- When weights or Python ML dependencies are missing, the service returns explicit diagnostic errors and **never fabricates predictions**.

### Example `/health` Response — Ready (HTTP `200`)

```json
{
  "status": "ok",
  "service": "AgriGrade Apple ML",
  "ai_ready": true,
  "supported_produce": ["apple"],
  "message": "Trained Apple ML service is ready.",
  "models": {
    "ready": true,
    "freshness_model": true,
    "defect_model": true,
    "freshness_model_loaded": true,
    "defect_model_loaded": true,
    "freshness_weights_present": true,
    "defect_weights_present": true,
    "missing_files": [],
    "missing_dependencies": [],
    "device": "cpu",
    "supported_produce": ["apple"],
    "errors": []
  }
}
```

### Example `/health` Response — Unavailable / Missing Weights (HTTP `503`)

```json
{
  "status": "degraded",
  "service": "AgriGrade Apple ML",
  "ai_ready": false,
  "supported_produce": ["apple"],
  "message": "Missing model weight file(s): models/apple_freshness_best.pt, models/apple_defects_best.pt.",
  "models": {
    "ready": false,
    "freshness_model": false,
    "defect_model": false,
    "freshness_model_loaded": false,
    "defect_model_loaded": false,
    "freshness_weights_present": false,
    "defect_weights_present": false,
    "missing_files": [
      "models/apple_freshness_best.pt",
      "models/apple_defects_best.pt"
    ],
    "missing_dependencies": ["torch", "torchvision", "ultralytics"],
    "device": "unavailable",
    "supported_produce": ["apple"],
    "errors": []
  }
}
```

## Dataset Preparation

Large datasets are ignored by Git. See [data/README.md](data/README.md) for dataset quality guidelines.

### 1. Apple Freshness Classification Dataset

Place deduplicated original apple photos under:

```text
data/raw/apple_freshness/
├── fresh/
├── ripe/
├── overripe/
└── decayed/
```

Prepare deterministic, deduplicated train/val/test splits (`70% / 15% / 15%`, fixed seed `42`):

```bash
python training/prepare_classifier_dataset.py
```

### 2. Apple Defect Segmentation Dataset

Prepare YOLO polygon segmentation images and labels using the 9 classes in `training/apple_defects.yaml` (`0: apple`, `1: rot`, `2: mold`, `3: bruise`, `4: dark_spot`, `5: cut`, `6: crack`, `7: discoloration`, `8: pest_damage`):

```text
data/processed/apple_defects/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Each labeled image must include an `apple` polygon and polygons for any visible defects.

## Training Commands

Install Python ML dependencies in a Python 3.10–3.12 virtual environment first:

```bash
pip install -r ml_backend/requirements.txt
```

### Train Freshness Classifier (EfficientNet-B0)

Validates all 4 classes and splits, handles class imbalance via inverse-frequency class weights, uses fixed seeds (`42`), saves the best validation checkpoint to `models/apple_freshness_best.pt`, and evaluates on the held-out test split:

```bash
python training/train_freshness.py
```

### Train Defect Segmentation Model (YOLO11-seg)

Validates `training/apple_defects.yaml` class mappings, split presence, and polygon labels, trains `yolo11n-seg.pt`, copies the best trained checkpoint (`weights/best.pt`) to `models/apple_defects_best.pt`, and evaluates on the held-out test split if present:

```bash
python training/train_defects.py
```

## Evaluation Commands

### Evaluate Freshness Classifier (Held-out Test Split)

Reports sample count, accuracy, macro & weighted precision/recall/F1, per-class metrics, and confusion matrix (also written to `runs/apple_freshness_eval.json`):

```bash
python training/evaluate_freshness.py
```

### Evaluate Defect Segmentation Model (Held-out Test Split)

Validates model/config class mappings and reports box & segmentation precision, recall, mAP50, mAP50-95, and per-class metrics (also written to `runs/apple_defects_eval/metrics.json`):

```bash
python training/evaluate_defects.py
```

## Running the Complete Application Locally

### 1. Configure Environment

```bash
cp .env.example .env
```

For Gemini vision grading:

```env
ANALYSIS_PROVIDER=gemini
GEMINI_API_KEY=your_real_gemini_api_key
PORT=3000
VITE_API_URL=
```

For the custom Apple ML pipeline:

```env
ANALYSIS_PROVIDER=ml
ML_API_URL=http://localhost:8000
PORT=3000
VITE_API_URL=
```

### 2. Start the Web Application (Frontend + Express API)

```bash
npm install
npm run dev
```

Or build and run in production mode:

```bash
npm run build
NODE_ENV=production npm start
```

The web app runs on `http://localhost:3000`.

### 3. Start the Python FastAPI ML Service

```bash
python -m uvicorn ml_backend.main:app --reload --host 0.0.0.0 --port 8000
```

Verify ML readiness at `http://localhost:8000/health` and Express health at `http://localhost:3000/api/health`.

### 4. Run Automated Tests & Checks

```bash
npm run lint
npm run build
python -m pytest tests/ -v
```

## Known Limitations

- **Apple-only custom ML scope:** The trained PyTorch/YOLO pipeline supports Apple only; other produce types require `ANALYSIS_PROVIDER=gemini` until produce-specific labeled datasets and weights are trained.
- **Model weights & datasets not bundled:** Training data and `.pt` checkpoints are excluded from Git, so actual local ML model accuracy/mAP metrics remain unverified until trained on your dataset and evaluated with the scripts above.
- **Browser-local history & dashboard storage:** Inspection records are persisted in browser `localStorage` (`agrigrade_inspections_v1`) without storing original base64 images.
- **Size estimation requires a calibration marker:** Single-image grading estimates defect percentages relative to the detected produce mask and does not measure absolute physical size in millimeters without a reference marker.
