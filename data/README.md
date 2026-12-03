# AgriGrade Apple Dataset Catalog & Preparation Guide

Large image datasets and trained weights are intentionally **excluded from Git** via `.gitignore`.

## Verified Public Dataset Sources & Licenses

No single public open-license dataset directly provides all 4 AgriGrade freshness classes **and** all 9 YOLO defect polygon classes out of the box. Use the verified **CC BY 4.0** academic repositories below as legally clean raw image sources, then organize and annotate as documented below:

| Dataset | Host / DOI / URL | License | Relevant Apple Classes | What Still Needs Manual Work |
| --- | --- | --- | --- | --- |
| **FruitVision** (Bijoy et al., *Data in Brief* 2025) | Mendeley Data — DOI `10.17632/xkbjx8959c.2` (`https://data.mendeley.com/datasets/xkbjx8959c/2`) | **CC BY 4.0** | Original (non-augmented) `Fresh` and `Rotten` apples | Exclude `Formalin-mixed` & pre-augmented copies (`--exclude aug`). Manually curate `ripe` & `overripe` tiers. |
| **FruitNet** (Meshram & Patil, *Data in Brief* 2022) | Mendeley Data — DOI `10.17632/b6fftwbr2v` (`https://data.mendeley.com/datasets/b6fftwbr2v`) | **CC BY 4.0** | Smartphone `Good`, `Mixed`, and `Bad` apples in varied lighting/backgrounds | Map/sort `Mixed` and `Good` into `fresh`/`ripe`/`overripe`; excellent for held-out real-world phone-photo validation. |
| **Good and bad classification of apple** (Mandal & Sarkar, 2025) | Mendeley Data — DOI `10.17632/n2gsjb3vk3.1` (`https://data.mendeley.com/datasets/n2gsjb3vk3/1`) | **CC BY 4.0** | `Good` (blemish-free) vs `Bad` (bruised, cut, cracked, discolored, rotten) | Sub-sort `Bad` apples and add polygon annotations for YOLO segmentation. |
| **Mendeley "apple" defect dataset** (2025) | Mendeley Data — DOI `10.17632/zwy59mxryb.1` (`https://data.mendeley.com/datasets/zwy59mxryb/1`) | **CC BY 4.0** | Healthy, insect damage, rot, bruising, cracks, black spots, lesions, wrinkles | **Requires manual polygon annotation** (Labelme/CVAT) to export normalized YOLO segmentation `.txt` masks. |
| **MinneApple** (University of Minnesota) | GitHub (`https://github.com/nicolaihaeni/MinneApple`) | **MIT** | Apple instance segmentation masks | Orchard context; optional reference/pre-training for foreground `apple` polygons (no post-harvest defect masks). |

> **Important:** Because public datasets rarely separate `fresh`, `ripe`, and `overripe` cleanly—or include all 9 defect polygon masks—plan to curate `ripe`/`overripe` samples (or photograph apples over a 2-week ripening cycle) and manually annotate defect polygons using **Labelme** or **CVAT**.

---

## 1. Freshness Classification Dataset (`EfficientNet-B0`)

### Target Layout

```text
data/raw/apple_freshness/
├── fresh/
├── ripe/
├── overripe/
├── decayed/
└── sources.json   # Auto-generated source & license provenance registry
```

### Organize Downloaded Images with Source & License Tracking

Use `training/organize_downloaded_dataset.py` to import downloaded folders while automatically skipping pre-augmented copies, verifying image integrity, deduplicating by SHA-256, and recording provenance in `sources.json`:

```bash
python training/organize_downloaded_dataset.py \
  --source-dir path/to/extracted_fruitvision \
  --map Apple_Fresh:fresh \
  --map Apple_Rotten:decayed \
  --exclude aug \
  --source-name "FruitVision" \
  --license "CC BY 4.0" \
  --url "https://doi.org/10.17632/xkbjx8959c.2"
```

### Validate, Deduplicate & Split (`70% / 15% / 15%`, Seed `42`)

```bash
python training/validate_freshness_dataset.py --mode raw
python training/prepare_classifier_dataset.py
python training/validate_freshness_dataset.py --mode processed
```

Outputs:
- `data/processed/apple_freshness/{train,val,test}/{fresh,ripe,overripe,decayed}/`
- `data/processed/apple_freshness_manifest.csv` (`image_path`, `class`, `split`, `source_path`, `dataset_source`, `license`, `sha256`)

---

## 2. Defect Segmentation Dataset (`YOLO11-seg`)

### Required 9-Class Mapping (`training/apple_defects.yaml`)

`0: apple`, `1: rot`, `2: mold`, `3: bruise`, `4: dark_spot`, `5: cut`, `6: crack`, `7: discoloration`, `8: pest_damage`

Every labeled image **must** contain:
- One polygon for the visible foreground apple surface (`0: apple`).
- Polygons for every visible defect (`1..8`).

### Option A: Annotate Offline with Labelme & Convert Automatically

Annotate polygons in Labelme using the exact class names above, then convert and deterministically split into YOLO segmentation format:

```bash
python training/convert_labelme_to_yolo_seg.py \
  --input-dir path/to/labelme_annotated_apples \
  --source-name "AgriGrade Manual Polygon Set" \
  --license "CC BY 4.0"
```

### Option B: Export Directly from CVAT / Roboflow in YOLO Segmentation Format

Place images and normalized `.txt` polygon labels (`<class_id> <x1> <y1> <x2> <y2> <x3> <y3> ...` with coordinates in `[0.0, 1.0]`) into:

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

### Validate Defect Dataset Before Training

```bash
python training/validate_defects_dataset.py --require-test
```

Checks: YAML class alignment, corrupted images, missing/orphan labels, normalized `[0.0, 1.0]` polygon coordinates, presence of foreground `apple` polygon in every label file, per-class polygon counts, and cross-split SHA-256 leakage.

---

## 3. Real-World Validation Set (Unseen Phone Photos)

Maintain a separate folder of unseen smartphone photos (healthy, bruised, rotten, moldy, multi-defect apples under varied lighting, backgrounds, and camera angles) with a ground-truth CSV:

```csv
image_path,expected_freshness,expected_defects,expected_grade,lighting,background,angle,notes
samples/apple_01.jpg,fresh,,A,daylight,wood table,top,clean store apple
samples/apple_02.jpg,decayed,rot;mold,Reject,indoor,counter,side,extensive soft rot
```

After training both checkpoints, run:

```bash
python training/validate_real_world.py --csv data/real_world/ground_truth.csv
```

## Dataset Quality Rules

- Always split original images **before** any augmentation; never put augmented copies of the same original in both train and test.
- Keep dataset source/license metadata recorded in `sources.json` and the generated manifest CSVs.
- Include healthy apples alongside mild, moderate, and severe defects across varied lighting and non-white backgrounds.
