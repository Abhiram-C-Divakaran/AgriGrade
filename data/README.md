# AgriGrade Apple Dataset Catalog, Ingestion & Readiness Guide

Large image datasets, generated QA previews, and trained model weights are intentionally **excluded from Git** via `.gitignore`.

Phase 3 provides a complete, conservative dataset readiness pipeline before final model training. Every external dataset must be registered with a verified source URL and license in `data/manifests/dataset_sources.csv`.

## Directory Layout

```text
data/
├── VERSION                         # Dataset schema/release version tag
├── raw/
│   ├── freshness/                  # Raw external freshness downloads (optional staging input)
│   └── defects/                    # Raw external defect downloads
├── staging/
│   ├── freshness/<dataset_name>/   # Validated imported freshness images (UUID filenames)
│   └── defects/<dataset_name>/     # Validated imported defect images (UUID filenames)
├── processed/
│   ├── apple_freshness/            # train / val / test / {fresh,ripe,overripe,decayed}
│   └── apple_defects/              # images/{train,val,test} & labels/{train,val,test}
├── real_world_test/                # Strictly held-out smartphone photos (never trained on)
├── rejected/                       # Corrupted, invalid-format, or undersized rejected images
└── manifests/
    ├── apple_dataset_manifest.csv    # Master manifest template / ledger
    ├── dataset_sources.csv           # Licensed source registry (with annotation_type)
    ├── dataset_version.json          # Dataset version metadata
    └── verified_dataset_catalog.json # Audited public sources, SPDX licenses, and exclusions
```

---

## Verified Public Dataset Sources & Licenses

No single public open-license dataset directly provides all 4 AgriGrade freshness classes **and** all 9 YOLO defect polygon classes out of the box. Verified open repositories (checked directly against Hugging Face and Mendeley Data APIs):

| Dataset | Host / DOI / URL | License | Relevant Apple Classes | Status / Manual Work Needed |
| --- | --- | --- | --- | --- |
| **fruit-ripeness-12clases** (Ayala Hernandez et al., derived from *Fruit Ripeness* v3 by Muhammad's Workspace, Roboflow Universe) | Hugging Face (`https://huggingface.co/datasets/Carlosmg23/fruit-ripeness-12clases`) / Upstream (`https://universe.roboflow.com/muhammads-workspace-pehi8/fruit-ripeness-unjex-oenv5`) | **CC BY 4.0** | Session-grouped (`group_id` via MD5 + pHash) Apple crops: `Apple Unripe`, `Apple Ripe`, `Apple Overripe`, `Apple Rotten` (1,694 upstream total → 1,601 upstream non-conflicting → **1,589** physical `.jpg` files on disk → **1,519** valid `>= 128px` after rejecting 70 undersized crops) | Used for local freshness classifier (`Unripe`→`fresh`, `Ripe`→`ripe`, `Overripe`→`overripe`, `Rotten`→`decayed`). Image crops only—contains Roboflow mosaic/noise crops and no defect polygons. |
| **Fresh and Rotten Fruits Dataset** (Sultana, Jahan, & Uddin, *Data in Brief* 2022, via Project-AgML `raw` config) | Hugging Face (`https://huggingface.co/datasets/Project-AgML/fresh_rotten_fruit_classification`) / Mendeley DOI `10.17632/bdd69gyhv8.1` | **CC BY 4.0** | Original (non-augmented `raw` config) DSLR `fresh` apples (200) and `rotten` apples (200) | Used alongside `Carlosmg23` for initial local freshness baseline (`fresh`→`fresh`, `rotten`→`decayed`). Exclude the `augmented` config. |
| **FruitNet** (Meshram & Patil, *Data in Brief* 2022) | Mendeley Data — DOI `10.17632/b6fftwbr2v` (`https://data.mendeley.com/datasets/b6fftwbr2v`) | **CC BY 4.0** | Smartphone `Good`, `Mixed`, and `Bad` apples in varied lighting/backgrounds | Ambiguous labels (`Good`/`Mixed`/`Bad`) route to `label_review.csv` for human review; strong candidate for real-world smartphone diversity. |
| **Good and bad classification of apple** (Mandal & Sarkar, 2025) | Mendeley Data — DOI `10.17632/n2gsjb3vk3.1` (`https://data.mendeley.com/datasets/n2gsjb3vk3/1`) | **CC BY 4.0** | `Good` (blemish-free) vs `Bad` (bruised, cut, cracked, discolored, rotten) | Image-level labels only; requires manual polygon annotation for YOLO segmentation. |
| **Mendeley "apple" defect dataset** (2025) | Mendeley Data — DOI `10.17632/zwy59mxryb.1` (`https://data.mendeley.com/datasets/zwy59mxryb/1`) | **CC BY 4.0** | Image-level classes: healthy, insect damage, rot, bruising, cracks, lesions, black spots, wrinkles | **Classification only (no polygon masks).** Requires manual Labelme/CVAT polygon annotation before YOLO segmentation training. |
| **FruitVision** (Bijoy et al., *Data in Brief* 2025) | Mendeley Data — DOI `10.17632/xkbjx8959c.2` (`https://data.mendeley.com/datasets/xkbjx8959c/2`) | **CC BY-NC-ND 4.0** | Original `Fresh`, `Rotten`, and `Formalin-mixed` apples | Non-commercial / NoDerivatives license (`CC BY-NC-ND 4.0`); excluded from CC BY 4.0 training corpus. |
| **MinneApple** (University of Minnesota) | GitHub (`https://github.com/nicolaihaeni/MinneApple`) / HF `Project-AgML/apple_segmentation_minnesota` | **MIT** | Orchard apple instance segmentation masks (`apple` class only) | Orchard context with **zero post-harvest defect classes** (`annotation_type=polygon_segmentation` for `apple` only). |
| **Roboflow Apple Defects Detection** (`appledefectdetection` / `appledefectsdetection`) | Roboflow Universe (`https://universe.roboflow.com/appledefectdetection/apple-defects-yafjq`) | **MIT / CC BY 4.0** (verify per export) | Bounding-box detection labels (`bbox_only`) | **Bounding boxes only — never convert boxes into synthetic polygon masks.** Use only as raw RGB imagery for manual polygon tracing in CVAT/Labelme. |
| **CIDIS Apple Defects Dataset** (ICPRS 2024) | GitHub (`https://github.com/cidis-vision/apple-defects`) | **Unspecified** (no `LICENSE` file in repository) | Visible + 660 nm masks for `rot`, `bruise`, `spot` only | **Excluded until an explicit SPDX license is published**; also lacks class-0 `apple` foreground masks and 5 required defect classes (`mold`, `cut`, `crack`, `discoloration`, `pest_damage`). |

> **Public Defect Segmentation Annotation Gap:** Exhaustive verification across Hugging Face, GitHub, Zenodo, and Mendeley Data confirmed that **no public open-license dataset provides normalized polygon or pixel masks for all 9 required AgriGrade defect classes** (`apple`, `rot`, `mold`, `bruise`, `dark_spot`, `cut`, `crack`, `discoloration`, `pest_damage`). AgriGrade intentionally refuses to fabricate masks or convert image-level classification labels into fake segmentation masks.

---

## 1. Phase 3 Dataset Import & Ingestion

### A. Import a Licensed External Apple Dataset

Requires a documented `--source-url` and `--license`. Validates image format/readability/minimum size (`128px`), computes SHA-256 and 64-bit DCT perceptual hash, assigns deterministic UUIDv5 `image_id`s, copies valid files to `data/staging/<task>/<name>/`, copies invalid files to `data/rejected/<name>/`, logs rejections to `data/manifests/rejections_<name>.csv`, updates `data/manifests/apple_dataset_manifest.csv`, and registers the source in `data/manifests/dataset_sources.csv`:

```bash
python training/import_dataset.py \
  --source /path/to/downloaded_apple_dataset \
  --name dataset_name \
  --task freshness \
  --source-url https://example.org/dataset \
  --license "CC BY 4.0" \
  --license-url https://creativecommons.org/licenses/by/4.0/ \
  --classes "fresh,ripe,overripe,decayed"
```

Use `--task defects --annotation-type classification_only` (or `bbox_only`) when importing unannotated public RGB pools so AgriGrade stages raw images with `annotation_status="unlabeled"` and never mistakes classification or bounding-box files for polygon masks.

### B. Import Custom Smartphone Photos (Never Auto-Labeled)

```bash
python training/import_custom_images.py --source ./phone_photos --task freshness
python training/import_custom_images.py --source ./phone_photos --task defects
python training/import_custom_images.py --source ./held_out_phone_photos --task real_world_test
```

Custom phone photos are stored with `annotation_status="unlabeled"` and empty labels until reviewed manually. Held-out phone photos (`--task real_world_test`) are isolated under `data/real_world_test/custom/` with `split="real_world_test"`.

---

## 2. Image Validation, Deduplication & Label Normalization

```bash
# Validate image formats (JPG/JPEG/PNG/WEBP), decode integrity, and min dimensions (128x128)
python training/validate_images.py --source data/staging
# Optional: move rejected files out of staging into data/rejected/
python training/validate_images.py --source data/staging --move-rejected

# Detect SHA-256 exact duplicates, 64-bit pHash near-duplicates (Hamming <= 6),
# and cross-split / real_world_test data leakage
python training/deduplicate.py

# Normalize canonical freshness labels (fresh, ripe, overripe, decayed)
# and queue uncertain labels into data/manifests/label_review.csv
python training/normalize_labels.py
```

### Manual Review Workflows (Zero Auto-Guessing)
- **Ambiguous freshness labels (`data/manifests/label_review.csv`):** Review each pending row, enter one of `fresh`, `ripe`, `overripe`, `decayed` in `suggested_label`, set `review_status` to `resolved`, and re-run `python training/normalize_labels.py`. See [docs/DATASET_LABEL_GUIDE.md](../docs/DATASET_LABEL_GUIDE.md).
- **Exact duplicate records (`data/manifests/duplicates.csv`):** Inspect duplicate SHA-256 pairs across imported datasets, remove redundant rows or confirm canonical retention by setting `review_status` to `resolved`, and re-run `python training/deduplicate.py`.
- **Near-duplicate pairs (`data/manifests/near_duplicates.csv`):** Near-duplicates are never deleted automatically. Inspect flagged pairs, ensure near-identical photos stay in the same split (or remove duplicates), mark `review_status` as `resolved`, and re-run `python training/deduplicate.py`.

---

## 3. Leakage-Free Train / Validation / Test Splitting (`split_dataset.py`)

Split validated, deduplicated, human-reviewed images from `data/manifests/apple_dataset_manifest.csv` into `70% / 15% / 15%` (seed `42`) folders ready for **EfficientNet-B0** and **YOLO11-seg**:

```bash
python training/split_dataset.py --task all --seed 42
# Or split one task at a time:
python training/split_dataset.py --task freshness
python training/split_dataset.py --task defects --defect-labels-dir path/to/yolo_labels
# Optional: keep every image from each source_dataset inside a single split (requires >=3 sources per class):
python training/split_dataset.py --task all --seed 42 --group-by-source
```

Leakage guarantees enforced by `training/split_dataset.py`:
- Uses Union-Find clustering to keep `parent_image_id` augmentation families and near-duplicate pHash clusters in the **same split**.
- Writes `data/processed/apple_freshness/{train,val,test}/{fresh,ripe,overripe,decayed}/` and `data/processed/apple_defects/{images,labels}/{train,val,test}/`, updates the `split` column in `apple_dataset_manifest.csv`, emits deterministic per-split manifests (`data/manifests/train_manifest.csv`, `val_manifest.csv`, `test_manifest.csv`), and refreshes `dataset_version.json`.
- Excludes exact SHA-256 duplicates, rejected rows, `needs_review` / unlabeled rows, and any image matching `data/real_world_test/` by exact hash or near-duplicate pHash cluster.

See [docs/DATASET_MANIFEST_GUIDE.md](../docs/DATASET_MANIFEST_GUIDE.md) for the complete column-by-column manifest and QA report schema.

*(Alternative folder-only classifier preparation from `data/raw/apple_freshness/` remains available via `python training/prepare_classifier_dataset.py` and `python training/validate_freshness_dataset.py`.)*

---

## 4. Defect Segmentation Annotation & QA (`YOLO11-seg`)

Required 9-class mapping in `training/apple_defects.yaml`:

`0: apple`, `1: rot`, `2: mold`, `3: bruise`, `4: dark_spot`, `5: cut`, `6: crack`, `7: discoloration`, `8: pest_damage`

Every labeled image **must** include at least one `0: apple` foreground polygon plus polygons for every visible defect (`1..8`). See [docs/DEFECT_ANNOTATION_GUIDE.md](../docs/DEFECT_ANNOTATION_GUIDE.md).

### Package & Pre-Screen Unlabeled RGB Pools for CVAT / Labelme Annotation

```bash
# Pre-screen for resolution, sharpness, synthetic impulse noise (e.g. Roboflow salt-and-pepper crops),
# and near-duplicates, then chunk into manageable 50-image annotator parts:
python training/prepare_annotation_batch.py \
  --batch-name phase6_sultana_dslr_clean_batch \
  --max-images 0 \
  --source agmlsultana \
  --include-freshness-pool \
  --chunk-size 50 \
  --min-resolution 400 \
  --min-sharpness 20 \
  --max-impulse-noise-ratio 0.002 \
  --dedup-phash-threshold 6
```

Every excluded candidate is logged to `batch_prescreening_exclusions.csv`. Visual inspection in Phase 6 confirmed that `agmlsultana` (`400` DSLR photos, `395` passing pre-screening) provides clean high-resolution whole apples ideal for polygon annotation, whereas `carlosripeness` contains Roboflow mosaic/salt-and-pepper-augmented crops that should be screened out before defect polygon tracing.

### Convert CVAT (COCO 1.0 JSON) or Labelme Polygons into Phase 3 Staging / YOLO Splits

```bash
# Option A: CVAT / COCO 1.0 polygon JSON export -> Phase 3 staging + master manifest
python training/convert_coco_to_yolo_seg.py \
  --coco-json path/to/cvat_export/instances_default.json \
  --images-dir path/to/cvat_images \
  --source-name cvat_apple_batch_1 \
  --source-url https://example.org/cvat-batch-1 \
  --license "CC BY 4.0" \
  --mode staging \
  --quarantine-invalid

# Option B: Labelme polygon JSON annotations -> Phase 3 staging (or --mode processed for direct splits)
python training/convert_labelme_to_yolo_seg.py \
  --input-dir path/to/labelme_annotated_apples \
  --mode staging \
  --source-name labelme_apple_batch_1 \
  --url local_capture \
  --license "user-owned" \
  --quarantine-invalid
```

Both converters enforce strict anti-fabrication checks: bounding-box-only entries (`segmentation: []`, RLE dicts, or Labelme `shape_type="rectangle"`) and images missing a foreground `0: apple` polygon are never silently dropped or converted to fake masks—with `--quarantine-invalid`, every exclusion is logged to `data/manifests/annotation_exclusions_<source>.csv` and ambiguous images are queued in `data/manifests/annotation_review.csv`.

### Audit Missing Defect Classes & Generate Verified-vs-Target Acquisition Report

```bash
python training/defect_acquisition_plan.py
```

Writes verified imported counts, polygon-annotated image & instance counts per class, remaining deficits, source provenance & licenses, duplicate/leakage counts, invalid/excluded/ambiguous annotation counts, split distribution, real-world test coverage, audited public catalog (`data/manifests/verified_dataset_catalog.json`), and live readiness blockers to `artifacts/defect_acquisition_plan.json` and `artifacts/defect_acquisition_plan.md`.

### Validate Segmentation Annotations & Generate Visual QA Previews

```bash
python training/validate_annotations.py --dataset data/processed/apple_defects
python training/validate_defects_dataset.py --require-test
python training/preview_annotations.py --dataset data/processed/apple_defects --count 50
python training/dataset_report.py
```

Outputs:
- `artifacts/annotation_validation_report.csv` and `artifacts/annotation_validation_summary.json` (detects duplicate/conflicting polygons, degenerate zero-area polygons, missing class-0 `apple` masks, and flags 4-point axis-aligned rectangle defect warnings)
- `artifacts/annotation_previews/*.jpg` and `artifacts/annotation_previews/preview_qa_checklist.csv` (color-coded Pillow polygon overlays + persistent human QA sign-off ledger)
- `data/manifests/annotation_audit_trail.csv` (lifecycle trail for `accepted`, `quarantined`, `ambiguous_review`, `corrected`, and `qa_approved` annotations)
- `artifacts/dataset_report.json` and `artifacts/dataset_report.csv`

---

## 5. Dataset Readiness Gate (`prepare_all_data.py`)

Run the end-to-end readiness gate before starting final production training:

```bash
python training/prepare_all_data.py
```

This checks directory structure, image integrity, master manifest and source/license registration, exact/near duplicates, cross-split and `real_world_test` leakage, freshness class counts (`>= 1000` per class), defect polygon counts (`>= 3000` `apple` masks and per-defect minimums), train/val/test split population, and the separate held-out real-world phone-photo test set (`>= 200` images). It writes `artifacts/dataset_readiness_report.json` and exits with code `3` (`DATASET READY FOR TRAINING: NO`) whenever any mandatory requirement is missing.

Only proceed to final production training when `prepare_all_data.py` reports:

```text
DATASET READY FOR TRAINING: YES
```

### How to Interpret the Readiness Report (`artifacts/dataset_readiness_report.json`)

- **Exit code & console verdict:** `0` with `DATASET READY FOR TRAINING: YES` means every conservative threshold and integrity check passed. Exit code `3` with `DATASET READY FOR TRAINING: NO` lists every unmet requirement under `BLOCKERS:`.
- **`freshness_counts` & `defect_instances`:** Counts unique, non-augmented, non-rejected original images per freshness class (`>= 1,000` each) and validated YOLO polygon instances (`apple >= 3,000`; `rot >= 1,000`; `bruise >= 700`; `dark_spot >= 700`; `discoloration >= 500`; `mold >= 300`; `cut >= 300`; `crack >= 300`; `pest_damage >= 200`).
- **`validation_checks` & `manifest_integrity`:** Every counter (`staging_images_invalid`, `real_world_images_invalid`, `processed_freshness_corrupted`, `pending_exact_duplicates`, `pending_near_duplicates`, `cross_split_leakage`, `pending_label_review`, `invalid_defect_labels`, `inconsistent_labels`, `annotation_critical_errors`) must be `0`, and `manifest_integrity` must report zero missing columns, missing provenance rows, or invalid splits.
- **`artifacts/dataset_report.json`:** Inspect `freshness_imbalance_ratio`, `source_split_distribution`, and `sources_spanning_multiple_splits` to review class balance and source coverage across `train`, `val`, and `test`.
- **Proceeding to training after `YES`:** Run `python training/train_freshness.py`, `python training/evaluate_freshness.py`, `python training/train_defects.py`, `python training/evaluate_defects.py`, and `python training/validate_real_world.py --csv data/real_world_test/ground_truth.csv` (see [models/README.md](../models/README.md)).

## 6. Real-World Validation Set (Unseen Phone Photos)

Keep `data/real_world_test/` completely outside training, validation, augmentation, and hyperparameter tuning. Once both models are trained, evaluate end-to-end grading on unseen smartphone photos using:

```bash
python training/validate_real_world.py --csv data/real_world_test/ground_truth.csv
```

## Data Leakage & Provenance Rules

- Split original image groups **before** any augmentation; never place an original in `train` and a rotated/cropped/re-encoded copy in `val`, `test`, or `real_world_test`.
- Never auto-label uncertain images without human review.
- Keep dataset source URLs and licenses recorded in `data/manifests/dataset_sources.csv` and generated manifests.

---

## Common Troubleshooting

| Symptom / Blocker | Cause | Resolution |
| --- | --- | --- |
| `ValueError: A documented source URL and license are required` | `import_dataset.py` was called with blank `--source-url` or `--license`. | Re-run with the verified repository URL and SPDX license (e.g. `--license "CC BY 4.0"`). |
| `Image validation found N invalid or corrupted image(s)` | Unsupported formats (`.bmp`, `.gif`, `.heic`), empty/truncated files, or images smaller than `128x128` exist in `data/staging/` or `data/real_world_test/`. | Inspect `data/manifests/image_rejections.csv` and move invalid files out using `python training/validate_images.py --source data/staging --move-rejected`. |
| `N freshness labels still need manual review` | Source folder names were blank, ambiguous (`good`, `bad`, `mixed`, `unripe`), or conflicted across exact duplicates. | Open `data/manifests/label_review.csv`, set `suggested_label` (`fresh`, `ripe`, `overripe`, or `decayed`), change `review_status` to `resolved`, and re-run `python training/normalize_labels.py`. |
| `N exact-duplicate / near-duplicate pairs still require review` | `duplicates.csv` or `near_duplicates.csv` contains rows with `review_status=pending`. | Inspect the flagged pairs, remove duplicates or ensure related shots stay in one split, set `review_status=resolved`, and re-run `python training/deduplicate.py`. |
| `Detected N cross-split or real-world-test leakage record(s)` | The same or near-identical image appears in more than one of `train`, `val`, `test`, or `real_world_test`. | Check `data/manifests/cross_split_leakage.csv`, remove the overlapping file(s) from training/validation, and re-run `python training/split_dataset.py --task all --seed 42`. |
| `missing apple foreground polygon (class 0)` | A YOLO `.txt` label in `data/processed/apple_defects/labels/` omits class `0` (`apple`), which is required as the defect-area denominator. | Add the foreground `apple` polygon in Labelme/CVAT, re-export, and re-run `python training/validate_annotations.py`. |
| `coordinate X outside 0..1` or `polygon requires at least 3 x/y points` | Raw pixel coordinates or bounding boxes (`4` numbers) were exported instead of normalized YOLO segmentation polygons. | Re-export using YOLO segmentation polygon format (normalized `[0.0, 1.0]`, at least 3 `(x, y)` pairs per object) or convert Labelme JSONs via `training/convert_labelme_to_yolo_seg.py`. |
| `Freshness class X has N unique original images; target is at least 1000 originals` | Augmented copies (`is_augmented=true`) or duplicate hashes do not count toward the conservative 1,000-original threshold. | Collect additional distinct real apple photos for the under-represented class rather than duplicating or augmenting existing images. |
| `ModuleNotFoundError: No module named 'training'` | Scripts or `pytest` were executed outside the repository root directory. | Run commands from the repository root (`cd AgriGrade-main`) using `python training/<script>.py` or `python -m pytest tests/ -v`. |
