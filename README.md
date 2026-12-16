# AgriGrade AI

AgriGrade AI is a web-based fruit and vegetable quality-grading application built for fast, objective, camera-based produce inspection. It supports two interchangeable analysis providers—**Google Gemini Vision** (multi-produce) and a **custom Python FastAPI Apple ML pipeline** (EfficientNet-B0 freshness classifier + YOLO11 defect segmentation)—paired with persistent inspection history and live dashboard analytics.

## Main Features

- **Image-Based Produce Grading (`/grade`):** Upload JPG/JPEG/PNG/WEBP images (drag-and-drop or file picker, up to 10 MB) or capture photos live from a device camera, validate inputs, and view quality score (0–100), grade (`A`, `B`, `C`, `D`, `Reject`), freshness/ripeness stage, detected defects with bounding-box overlays, affected surface area, recommendation, and analysis provider metadata.
- **Persistent Inspection History (`/history`):** Automatically saves every valid AI grading result to browser `localStorage` (`agrigrade_inspections_v1`) with search by ID or produce, grade and date filters, detailed modal view, single/all delete confirmation, pagination, cross-tab live sync, and RFC 4180 CSV export.
- **Real-Time Analytics Dashboard (`/dashboard`):** Computes live metrics directly from saved inspections—total inspections, today's count, average quality score, rejection rate, 5-grade breakdown (`A`–`Reject`), grade distribution chart, 7-calendar-day volume & score trend (omitting scores on zero-inspection days), ordered common defect frequencies, recent inspections table, and CSV report export.
- **Dual-Provider AI/ML Architecture:** Switch seamlessly between `ANALYSIS_PROVIDER=gemini` and `ANALYSIS_PROVIDER=ml`, with strict input/output validation, accurate readiness diagnostics (`/api/health` and `/health`), and zero fabricated predictions when API keys or trained weights are missing.

## System Architecture

```text
Browser (React 19 + TypeScript + Vite + Tailwind CSS + Recharts)
  ├── /              -> Landing page
  ├── /grade         -> Produce selection, upload/camera capture, grading report
  ├── /history       -> Persistent inspection history (localStorage), filters, modal, CSV export
  ├── /dashboard     -> Live analytics calculated from saved inspection records
  ├── /how-it-works  -> Pipeline overview
  └── /about         -> Project mission & impact
        │
        ▼
Express API Server (server.ts — TypeScript + Multer + CORS)
  ├── GET  /api/health   -> Provider readiness, supported produce, upstream ML diagnostics
  └── POST /api/analyze  -> Validates produce, MIME, magic bytes, <= 10 MB size
        │
        ├── ANALYSIS_PROVIDER=gemini
        │     └── Google Gemini Vision (gemini-2.5-flash) -> strict JSON schema validation
        │
        └── ANALYSIS_PROVIDER=ml
              └── Python FastAPI ML Service (ml_backend/main.py)
                    ├── GET  /health, /api/health -> Loaded models, weights, deps, device
                    └── POST /api/analyze         -> Apple-only trained ML pipeline:
                          ├── PIL image integrity validation
                          ├── EfficientNet-B0 freshness classifier (models/apple_freshness_best.pt)
                          ├── YOLO11 segmentation defect detector (models/apple_defects_best.pt)
                          │     └── Affected area = union(defect masks ∩ apple mask) / apple mask
                          └── Explainable scoring engine (ml_backend/scoring.py)
```

## Technologies Used

- **Frontend:** React 19, TypeScript, Vite 6, Tailwind CSS 4, React Router 7, Recharts 3, Lucide React
- **Web API Server:** Node.js, Express 4, Multer 2, `@google/genai`, `tsx`, `esbuild`
- **Python ML Service:** FastAPI, Uvicorn, Pillow, NumPy, PyTorch / Torchvision (`EfficientNet-B0`), Ultralytics (`YOLO11-seg`), OpenCV, scikit-learn, PyYAML
- **Testing:** TypeScript (`tsc --noEmit`), `tsx` frontend/storage/dashboard test suite, `pytest` + `httpx` Python scoring, API, training-validation, and Express/FastAPI integration tests

## Installation

### Prerequisites

- **Node.js** 20+ and **npm**
- **Python** 3.10+ (for FastAPI ML service and Python tests; Python 3.10–3.12 recommended when installing PyTorch/Ultralytics for model training and local ML inference)

### 1. Install Web Dependencies

```bash
npm install
```

### 2. Install Python Dependencies (Optional unless running the Python ML Service or pytest)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# Lightweight API + automated tests (without PyTorch/Ultralytics):
pip install -r ml_backend/requirements-test.txt

# OR full ML training & local inference stack (PyTorch, Torchvision, Ultralytics, OpenCV):
pip install -r ml_backend/requirements.txt
```

## Environment Configuration

Copy `.env.example` to `.env` (never commit `.env` to Git):

```bash
cp .env.example .env
```

### Option A: Groq Vision Provider (Multi-Produce)

```env
ANALYSIS_PROVIDER="groq"
GROQ_API_KEY="your_real_groq_api_key"
GROQ_MODEL="qwen/qwen3.8-27b"
PORT="3000"
VITE_API_URL=""
```

### Option B: Google Gemini Vision Provider (Multi-Produce)

```env
ANALYSIS_PROVIDER="gemini"
GEMINI_API_KEY="your_real_gemini_api_key"
PORT="3000"
VITE_API_URL=""
```

### Option C: Custom Python Apple ML Provider (Apple Only, with Optional Gemini Fallback)

```env
ANALYSIS_PROVIDER="ml"
ML_API_URL="http://localhost:8000"
ML_FALLBACK_TO_GEMINI="false"
# Optional: set ML_FALLBACK_TO_GEMINI="true" and provide GEMINI_API_KEY to fall back
# transparently to Gemini Vision when ML is unavailable, missing weights, or asked for non-Apple produce.
GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
PORT="3000"
VITE_API_URL=""
```

### Environment Variables Reference

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANALYSIS_PROVIDER` | `gemini` | Active backend provider: `groq`, `gemini`, or `ml` |
| `GROQ_API_KEY` | *(unset)* | Required when `ANALYSIS_PROVIDER="groq"` |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Optional Groq multimodal vision model override |
| `GEMINI_API_KEY` | *(unset)* | Required for Gemini provider or when `ML_FALLBACK_TO_GEMINI="true"` |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Optional Gemini vision model override |
| `ML_API_URL` | `http://localhost:8000` | Base URL of the Python FastAPI ML service |
| `ML_FALLBACK_TO_GEMINI` | `false` | When `true` in `ml` mode with a valid `GEMINI_API_KEY`, transparently falls back to Gemini Vision (response marks `provider: "gemini"` and `fallback_used: true`) |
| `PORT` | `3000` | Express server port |
| `VITE_API_URL` | `""` | Optional frontend API base URL when hosted on a different origin |
| `FRESHNESS_WEIGHTS_PATH` | `models/apple_freshness_best.pt` | Optional override path for the EfficientNet-B0 checkpoint |
| `DEFECT_WEIGHTS_PATH` | `models/apple_defects_best.pt` | Optional override path for the YOLO11 segmentation checkpoint |

## Running the Application

### 1. Start Frontend + Express Backend

**Development mode** (Express serves `/api/*` and mounts Vite dev middleware on `http://localhost:3000`):

```bash
npm run dev
```

**Production build & start:**

```bash
npm run build
# Windows PowerShell:
$env:NODE_ENV="production"; npm start
# macOS / Linux:
# NODE_ENV=production npm start
```

### 2. Start Python FastAPI ML Service (Required when `ANALYSIS_PROVIDER="ml"`)

```bash
python -m uvicorn ml_backend.main:app --reload --host 0.0.0.0 --port 8000
```

Health checks:
- Express API: `http://localhost:3000/api/health`
- Python ML Service: `http://localhost:8000/health`

## Testing & Continuous Integration

Run all verified automated checks from the repository root:

```bash
npm install
npm run lint
npm run build
npm run test:frontend
python -m pytest tests/test_scoring.py -v
python -m pytest tests/test_training_validation.py -v
python -m pytest tests/test_ml_api.py -v
python -m pytest tests/test_api_integration.py -v
python -m pytest tests/ -v
```

*(Run `npm run build` before `pytest` so `dist/server.cjs` exists and `tests/test_api_integration.py` executes rather than skipping.)*

### Latest Verified Automated Results

- `npm install`: **PASS**
- `npm run lint` (`tsc --noEmit`): **PASS** (0 errors)
- `npm run build` (`vite build` + `esbuild server.ts`): **PASS**
- `npm run test:frontend` (`tests/frontend.test.tsx`): **PASS** (6/6 groups — `localStorage` persistence, duplicate guard, corrupted storage recovery, filtering, Dashboard 5-grade & 7-day analytics, RFC 4180 CSV export, all 6 routes, 404 fallback, and responsive navigation)
- `python -m pytest tests/ --ignore=tests/test_real_models_integration.py -v` (lightweight CI suite): **PASS — 96 passed, 0 failed, 0 skipped**:
  - `tests/test_scoring.py` (31 passed): grade thresholds, score bounds, mold/rot/freshness caps, malformed inputs
  - `tests/test_training_validation.py` (11 passed): split separation, `apple_defects.yaml` mapping, polygon/normalized-coord label checks, freshness & defect dataset audit scripts, source provenance & manifest generation (`apple_freshness_provenance.json`, `apple_defects_provenance.json`), Labelme conversion, and real-world validator readiness guards
  - `tests/test_phase3_dataset_pipeline.py` (20 passed): dataset source discovery, licensed & custom phone-photo importers, image validation & combined rejection reports, SHA-256 & pure-NumPy 64-bit pHash deduplication with exact/near review-status preservation, cross-split & `real_world_test` leakage detection, freshness & defect label normalization, conflicting duplicate label detection & manual-review queue, cluster-atomic & `--group-by-source` leakage-free splitting + reproducible `train`/`val`/`test` CSV manifests (`split_dataset.py`), YOLO annotation validation & Pillow QA previews, conservative PR #3 threshold guardrails, class-imbalance & source-split reporting (`dataset_report.py`), and full 8-step `prepare_all_data.py` readiness gate (positive & negative failure cases)
  - `tests/test_phase4_defect_readiness.py` (6 passed): CVAT/COCO 1.0 polygon conversion (staging + processed), strict bbox-only & Labelme rectangle anti-fabrication rejection, `annotation_type` source distinction, itemized 9-class defect acquisition plan generation, `train_defects.py` mandatory readiness-gate enforcement & provenance report (config, dataset version, SHA-256), and dual-model segmentation mask polygon (`mask_polygon` / `apple_mask_polygon`) API contract
  - `tests/test_phase5_acquisition_and_annotation.py` (4 passed): audited `verified_dataset_catalog.json` policy & exclusion verification, zero-silent-exclusion quarantine logging (`annotation_exclusions_*.csv`) and ambiguous review routing (`annotation_review.csv`) in CVAT/COCO & Labelme converters + readiness-gate blocking, CVAT/Labelme annotation batch packager (`prepare_annotation_batch.py`), and Phase 5 verified-vs-target acquisition report validation
  - `tests/test_phase6_annotation_qa_and_eval.py` (4 passed): pre-annotation batch quality/impulse-noise/near-duplicate screening & 50-image chunking, duplicate/conflicting/zero-area/bbox-like polygon QA checks (`validate_annotations.py`), visual QA sign-off checklist (`preview_qa_checklist.csv`) & lifecycle audit trail (`annotation_audit_trail.csv`), confusion-matrix TP/FP/FN derivation (`evaluate_defects.py`), and real-world latency/hardware/per-class failure telemetry (`validate_real_world.py`)
  - `tests/test_ml_api.py` (15 passed): FastAPI health & partial-load checks, input validation, missing weights (`503`), unsupported produce (`422`), invalid inference output (`502`), freshness classification pipeline, multi-class defect segmentation & mask resizing, overlapping-mask union area, and PIL RGB / `imgsz=640` Ultralytics regression check
  - `tests/test_api_integration.py` (5 passed): live Express bundle (`dist/server.cjs`) + live `uvicorn` FastAPI integration, SPA fallback, missing Gemini/Groq keys (`503`), isolated missing ML weights (`503`), unsupported produce (`422`), mocked upstream contract/error sanitization (including segmentation polygon pass-through), opt-in `ML_FALLBACK_TO_GEMINI`, and Groq Vision OpenAI-compatible grading
- `python -m pytest tests/ -v -rs` (complete suite including real-checkpoint integration tests): **97 passed, 0 failed, 2 skipped**:
  - `tests/test_real_models_integration.py` (1 passed, 2 skipped): **PASS** on real local `models/apple_freshness_best.pt` loading, unmocked `classify_freshness()` inference on a held-out test apple image, and honest HTTP `503` partial-readiness verification; **2 skipped** for full dual-model `/api/analyze` readiness because `models/apple_defects_best.pt` and `ultralytics` are not yet present.

> **Mocked Tests vs Real AI Inference:** `tests/test_ml_api.py` and `tests/test_api_integration.py` validate API contracts, error sanitization, and mask math using lightweight in-memory mocks and local test servers. `tests/test_real_models_integration.py` executes real unmocked PyTorch inference against the locally trained `models/apple_freshness_best.pt` checkpoint; full dual-model Apple ML grading (`/api/analyze`) remains gated (`503`) until a genuinely trained `models/apple_defects_best.pt` segmentation checkpoint is also available.

### GitHub Actions CI (`.github/workflows/ci.yml`)

Every push to `main` and every pull request automatically runs:
1. Node.js 20 setup + `npm install` + `npm run lint` + `npm run build` + `npm run test:frontend`
2. Python 3.12 setup + `pip install -r ml_backend/requirements-test.txt`
3. Python syntax check (`py_compile`) + all unit tests + Express–FastAPI integration tests (`pytest tests/ --ignore=tests/test_real_models_integration.py -v`), keeping lightweight CI cleanly separated from dataset- and checkpoint-dependent tests.

## End-to-End Demo Workflow

Use this walkthrough during evaluation:

1. **Configure & Start:** Set `ANALYSIS_PROVIDER="gemini"` with a valid `GEMINI_API_KEY` in `.env` and start the web app with `npm run dev`. Open `http://localhost:3000`.
2. **Navigate to Grade Produce:** Click **Grade Produce** (confirm the top-right status pill displays **AI Ready: Gemini**).
3. **Select Produce Type:** Choose a produce item (for example, **Apple** or **Mango**).
4. **Upload or Capture Image:** Drag and drop / browse for a JPG, PNG, or WEBP photo (or click **Take Photo** to capture from webcam) and confirm the preview and file size appear.
5. **Run Quality Analysis:** Click **Analyze Quality** and observe the loading progress state.
6. **Review Grading Report:** Inspect the Quality Grade (`A`–`Reject`), Quality Score (`0–100`), provider/model badge, freshness/ripeness stage, affected surface area, detected defects with bounding-box overlays, recommendation, and explanation. Confirm the green **Saved to inspection history (`INS-...`)** banner appears.
7. **Open Inspection History (`/history`):** Click **View History** to see the saved record. Refresh the browser (`F5`) to confirm persistence. Test search (by ID or produce), Grade filter, and Date filter.
8. **View Inspection Details:** Click the eye icon on any row to open the Inspection Details modal with full breakdown.
9. **Open Dashboard Analytics (`/dashboard`):** Verify that Total Inspected, Average Quality Score, Rejection Rate, 5-grade breakdown, Quality Grade Distribution chart, 7-day trend chart, Common Defects chart, and Recent Inspections table reflect the real saved inspections.
10. **Export CSV:** Click **Export CSV** on `/history` or **Export Report** on `/dashboard` and open the downloaded `.csv` file.
11. *(Optional — Demonstrate Custom ML Provider Readiness Honestly):* Switch `.env` to `ANALYSIS_PROVIDER="ml"`, start the Python FastAPI service (`python -m uvicorn ml_backend.main:app --port 8000`), restart Express, and open `/grade`. If trained `.pt` weights are not placed in `models/`, the UI accurately reports **ML Pipeline Not Ready** with the exact missing weight filenames (`models/apple_freshness_best.pt`, `models/apple_defects_best.pt`) and refuses to fabricate predictions.

## AI/ML Pipeline Details, Training & Evaluation

### Supported Produce Types

- **Gemini provider:** All 11 produce options in the UI.
- **Custom ML provider:** Currently **Apple only** (`422 UNSUPPORTED_PRODUCE` for other produce).

### Quality Scoring & Grade Thresholds (`ml_backend/scoring.py`)

| Score Range | Grade | Recommendation |
| --- | --- | --- |
| 90 – 100 | **A** | Premium retail |
| 75 – 89 | **B** | Normal retail |
| 55 – 74 | **C** | Processing or quick sale |
| 30 – 54 | **D** | Poor quality; avoid normal retail |
| 0 – 29 | **Reject** | Reject for normal retail |

Hard caps: `mold >= 5%` or `rot >= 10%` → `<= 54`; `mold >= 15%`, `rot >= 30%`, `severe_area >= 40%`, or `decayed` freshness → `<= 29`; `overripe` freshness → `<= 74`.

### Required Model Files & Readiness Behavior

Place trained checkpoints in `models/` (excluded from Git):

```text
models/
├── apple_freshness_best.pt   # EfficientNet-B0 freshness classifier
└── apple_defects_best.pt     # YOLO11 defect segmentation model
```

The FastAPI service loads models once at startup (no per-request reloading), reports `ai_ready: true` (`200`) only when **both** models are loaded, and reports `ai_ready: false` (`503`) if either model or dependency is missing.

<details>
<summary>Example <code>GET /health</code> responses (Ready 200 vs Unavailable 503)</summary>

**Ready (HTTP 200):**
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

**Unavailable / Missing Weights (HTTP 503):**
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

</details>

### Phase 3 — Dataset Acquisition, Ingestion, Annotation QA & Readiness Gate

Large datasets and generated previews are intentionally excluded from Git. Before running final production model training, prepare and audit the Apple dataset using the Phase 3 readiness pipeline documented in [data/README.md](data/README.md), [docs/DATASET_MANIFEST_GUIDE.md](docs/DATASET_MANIFEST_GUIDE.md), [docs/DATASET_LABEL_GUIDE.md](docs/DATASET_LABEL_GUIDE.md), and [docs/DEFECT_ANNOTATION_GUIDE.md](docs/DEFECT_ANNOTATION_GUIDE.md):

```bash
# 1. Import a licensed external Apple dataset (requires --source-url and --license)
python training/import_dataset.py \
  --source /path/to/dataset \
  --name dataset_name \
  --task freshness \
  --source-url https://example.org/dataset \
  --license "CC BY 4.0"

# 2. Import custom smartphone Apple photos (never auto-labeled; held-out test set kept separate)
python training/import_custom_images.py --source ./phone_photos --task freshness
python training/import_custom_images.py --source ./phone_photos --task defects
python training/import_custom_images.py --source ./held_out_phone_photos --task real_world_test

# 3. Validate images, detect exact/near duplicates & split leakage, normalize labels, and create leakage-free splits
python training/validate_images.py --source data/staging
python training/deduplicate.py
python training/normalize_labels.py
python training/split_dataset.py --task all --seed 42
python training/validate_annotations.py --dataset data/processed/apple_defects
python training/preview_annotations.py --dataset data/processed/apple_defects --count 50
python training/defect_acquisition_plan.py
python training/dataset_report.py

# 4. Run the conservative end-to-end readiness gate (exits 3 until all mandatory checks pass)
python training/prepare_all_data.py
```

For CVAT (COCO 1.0 JSON) or Labelme polygon annotations, package unlabeled licensed RGB batches with `python training/prepare_annotation_batch.py --batch-name <batch> --include-freshness-pool`, then import completed polygons via `python training/convert_coco_to_yolo_seg.py --mode staging --quarantine-invalid` or `python training/convert_labelme_to_yolo_seg.py --mode staging --quarantine-invalid` (both log exclusions to `data/manifests/annotation_exclusions_*.csv`, route ambiguous tags to `data/manifests/annotation_review.csv`, and refuse to convert bounding boxes into synthetic masks). See `data/manifests/verified_dataset_catalog.json` for the audited open-license dataset catalog. `split_dataset.py` also generates deterministic per-split manifests (`data/manifests/train_manifest.csv`, `val_manifest.csv`, `test_manifest.csv`) alongside `data/processed/`. Only proceed to final production training once `prepare_all_data.py` reports `DATASET READY FOR TRAINING: YES` (`train_defects.py` enforces this gate automatically). For troubleshooting common blockers (missing license metadata, ambiguous labels, duplicate reviews, or missing class-0 `apple` polygons), see [data/README.md](data/README.md#common-troubleshooting).

### Model Training & Held-Out Evaluation Commands

- **Freshness Classification (`data/raw/apple_freshness/`):** Four class subfolders (`fresh/`, `ripe/`, `overripe/`, `decayed/`). Avoid placing augmented copies of the same original across splits.
- **Defect Segmentation (`data/processed/apple_defects/`):** YOLO polygon annotations (`<class_id> <x1> <y1> <x2> <y2> <x3> <y3> ...` with coordinates normalized to `[0.0, 1.0]`) using the 9 classes in `training/apple_defects.yaml` (`0: apple`, `1: rot`, `2: mold`, `3: bruise`, `4: dark_spot`, `5: cut`, `6: crack`, `7: discoloration`, `8: pest_damage`). Every labeled image must include a foreground `apple` (`class 0`) polygon.

```bash
# 1. Validate raw freshness images (corrupt files, class balance, duplicates)
python training/validate_freshness_dataset.py --mode raw

# 2. Prepare deduplicated Apple freshness train/val/test splits (70/15/15, seed 42)
python training/prepare_classifier_dataset.py

# 3. Validate prepared freshness splits (checks cross-split SHA-256 leakage & split balance)
python training/validate_freshness_dataset.py --mode processed

# 4. Train EfficientNet-B0 freshness classifier -> models/apple_freshness_best.pt
python training/train_freshness.py

# 5. Evaluate freshness classifier on held-out test split (accuracy, P/R/F1, confusion matrix)
python training/evaluate_freshness.py

# 6. Validate YOLO11 defect segmentation dataset (missing labels, apple polygon, [0,1] coords, leakage)
python training/validate_defects_dataset.py --require-test

# 7. Train YOLO11 defect segmentation -> models/apple_defects_best.pt
python training/train_defects.py

# 8. Evaluate YOLO11 segmentation on held-out test split (box & mask P/R/mAP50/mAP50-95)
python training/evaluate_defects.py
```

## Verified ML Training & Evaluation Status

Large datasets (`data/raw/`, `data/processed/`) and model checkpoints (`models/*.pt`) are excluded from Git via `.gitignore` (see [data/README.md](data/README.md) and [models/README.md](models/README.md) for artifact management, checksums, and reproducible setup).

- **Apple Freshness Classifier (`models/apple_freshness_best.pt`, EfficientNet-B0) — Trained, Evaluated & Released (`model-apple-freshness-v0.1`):**
  - **Datasets (both CC BY 4.0):** `Carlosmg23/fruit-ripeness-12clases` (`1,589` physical files on disk → `1,519` valid `>=128px`, `70` undersized crops rejected) + `Project-AgML/fresh_rotten_fruit_classification` `raw` DSLR config (`400` valid photos, DOI `10.17632/bdd69gyhv8.1`).
  - **Prepared splits (`apple-dataset-v0.1`, seed 42, 0 corrupted, 0 exact/near-duplicate/session leakage):** `1,919` valid originals (`1,472` train / `239` val / `208` held-out test) across `fresh` (`494`), `ripe` (`581`), `overripe` (`331`), and `decayed` (`513`).
  - **Independent held-out test metrics (`runs/apple_freshness_eval.json`, `runs/apple_freshness_training.json`, 208 samples, best val epoch 14):** Accuracy **88.46%** (`0.8846`), Macro Precision **0.8748**, Macro Recall **0.8776**, Macro F1 **0.8754**, Weighted F1 **0.8850** (per-class F1: `decayed` `0.9091`, `fresh` `0.8909`, `ripe` `0.8780`, `overripe` `0.8235`; checkpoint size `16,349,573` bytes; SHA-256: `729783e6e0c87fda8c5e971bdcb7044efec2bbfdf4a2fc1845cf5ba239902a97`). See [models/README.md](models/README.md) for GitHub Release download and SHA-256 verification commands.
- **Apple Defect Segmentation (`models/apple_defects_best.pt`, YOLO11-seg) — Blocked at Readiness Gate (`0` Human Polygon Annotations):**
  - Not yet trained because `0` human-verified polygon annotations exist across the 9 required classes (`apple`, `rot`, `mold`, `bruise`, `dark_spot`, `cut`, `crack`, `discoloration`, `pest_damage`). `prepare_all_data.py` exits `3` (`DATASET READY FOR TRAINING: NO`); masks are never fabricated from classification labels or bounding boxes.
  - Because `models/apple_defects_best.pt` is absent, the FastAPI service accurately reports `ai_ready: false` (`503`, `ML_PARTIALLY_LOADED`) and refuses full `/api/analyze` ML grading until defect segmentation is also trained.

## Known Limitations

- **Custom Apple ML pipeline is partially trained:** The EfficientNet-B0 freshness classifier has been trained and evaluated locally (`models/apple_freshness_best.pt`, published via GitHub Release `model-apple-freshness-v0.1`), while the YOLO11 defect segmentation model (`models/apple_defects_best.pt`) remains blocked pending human 9-class polygon annotations before full custom ML grading (`/api/analyze`) can become ready (`ai_ready: true`). Use `ANALYSIS_PROVIDER=gemini` or `ANALYSIS_PROVIDER=groq` (or opt-in `ML_FALLBACK_TO_GEMINI=true`) for complete end-to-end grading today.
- **Freshness sample volume & real-world validation gap:** All four freshness classes (`fresh` 494, `ripe` 581, `overripe` 331, `decayed` 513) remain below the conservative 1,000-originals-per-class readiness target (`overripe` held-out support is only `25`), and `0 / 200` strictly held-out real-world smartphone photographs have been collected for `training/validate_real_world.py`.
- **Custom ML scope is Apple only:** Other produce types use the Gemini provider until produce-specific models are trained.
- **Browser-local persistence:** Inspection history and dashboard analytics use browser `localStorage` (`agrigrade_inspections_v1`) without storing original base64 images and without a remote multi-user database.
- **No absolute physical size measurement:** Single-image grading estimates defect surface percentage relative to the visible produce mask; physical size measurement requires a calibration marker.
