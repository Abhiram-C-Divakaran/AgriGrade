# AgriGrade Apple Dataset Catalog & Preparation Guide

Large image datasets and trained weights are intentionally **excluded from Git** via `.gitignore`.

## Verified Public Dataset Sources & Licenses

No single public open-license dataset directly provides all 4 AgriGrade freshness classes **and** all 9 YOLO defect polygon classes out of the box. Use the verified public repositories below (checked directly against Hugging Face and Mendeley Data APIs) as legally clean raw image sources:

| Dataset | Host / DOI / URL | License | Relevant Apple Classes | Status / Manual Work Needed |
| --- | --- | --- | --- | --- |
| **fruit-ripeness-12clases** (Ayala Hernandez et al., derived from *Fruit Ripeness* v3 by Muhammad's Workspace, Roboflow Universe) | Hugging Face (`https://huggingface.co/datasets/Carlosmg23/fruit-ripeness-12clases`) / Upstream (`https://universe.roboflow.com/muhammads-workspace-pehi8/fruit-ripeness-unjex-oenv5`) | **CC BY 4.0** | Session-grouped (`group_id` via MD5 + pHash) Apple crops in 4 states: `Apple Unripe`, `Apple Ripe`, `Apple Overripe`, `Apple Rotten` (1,694 total; 1,601 non-conflicting) | **Used for Phase 6 freshness training** (`Unripe`→`fresh`, `Ripe`→`ripe`, `Overripe`→`overripe`, `Rotten`→`decayed`), preserving pre-computed `group_id` train/val/test splits to avoid cross-split session leakage. |
| **Fresh and Rotten Fruits Dataset** (Sultana, Jahan, & Uddin, *Data in Brief* 2022, via Project-AgML `raw` config) | Hugging Face (`https://huggingface.co/datasets/Project-AgML/fresh_rotten_fruit_classification`) / Mendeley DOI `10.17632/bdd69gyhv8.1` | **CC BY 4.0** | Original (non-augmented `raw` config) DSLR `fresh` apples (200) and `rotten` apples (200) | **Used for Phase 6 freshness training** (`fresh`→`fresh`, `rotten`→`decayed`). Exclude the `augmented` config. |
| **FruitNet** (Meshram & Patil, *Data in Brief* 2022) | Mendeley Data — DOI `10.17632/b6fftwbr2v` (`https://data.mendeley.com/datasets/b6fftwbr2v`) | **CC BY 4.0** | Smartphone `Good`, `Mixed`, and `Bad` apples in varied lighting/backgrounds | Useful for additional smartphone diversity or held-out real-world phone-photo validation. |
| **Good and bad classification of apple** (Mandal & Sarkar, 2025) | Mendeley Data — DOI `10.17632/n2gsjb3vk3.1` (`https://data.mendeley.com/datasets/n2gsjb3vk3/1`) | **CC BY 4.0** | `Good` (blemish-free) vs `Bad` (bruised, cut, cracked, discolored, rotten) | Image-level labels only; requires manual polygon annotation for YOLO segmentation. |
| **Mendeley "apple" defect dataset** (2025) | Mendeley Data — DOI `10.17632/zwy59mxryb.1` (`https://data.mendeley.com/datasets/zwy59mxryb/1`) | **CC BY 4.0** | Image-level classes: healthy, insect damage, rot, bruising, cracks, lesions, black spots, wrinkles | **Classification only (no polygon masks).** Requires manual Labelme/CVAT polygon annotation before YOLO segmentation training. |
| **FruitVision** (Bijoy et al., *Data in Brief* 2025) | Mendeley Data — DOI `10.17632/xkbjx8959c.2` (`https://data.mendeley.com/datasets/xkbjx8959c/2`) | **CC BY-NC-ND 4.0** | Original `Fresh`, `Rotten`, and `Formalin-mixed` apples | Non-commercial / NoDerivatives license (`CC BY-NC-ND 4.0`); excluded from Phase 6 CC BY 4.0 training corpus. |
| **MinneApple** (University of Minnesota) | GitHub (`https://github.com/nicolaihaeni/MinneApple`) / HF `Project-AgML/apple_segmentation_minnesota` | **MIT** | Orchard apple instance segmentation masks (`apple` class only) | Covers foreground `apple` in orchard trees only — **zero post-harvest defect classes**. |

> **Public Defect Segmentation Annotation Gap:** Exhaustive verification across Hugging Face, GitHub, Zenodo, and Mendeley Data confirmed that **no public open-license dataset provides normalized polygon or pixel masks for all 9 required AgriGrade defect classes** (`apple`, `rot`, `mold`, `bruise`, `dark_spot`, `cut`, `crack`, `discoloration`, `pest_damage`). AgriGrade intentionally refuses to fabricate masks or convert image-level classification labels into fake segmentation masks. Annotate real apple photos with Labelme or CVAT (including the mandatory `0: apple` foreground polygon plus visible defect polygons) before running `training/train_defects.py`.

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
- `data/processed/apple_freshness_provenance.json` (dataset sources, URLs, licenses, class/split distributions, manifest SHA-256, seed)

### Phase 6 Verified Freshness Corpus Summary (Local, Gitignored)

Prepared from the two verified **CC BY 4.0** datasets above (`Carlosmg23/fruit-ripeness-12clases` + `Project-AgML/fresh_rotten_fruit_classification` raw config), excluding conflicting annotations (`93`), pre-augmented copies (`12`), and exact/perceptual duplicates (`126`):

| Split | `fresh` | `ripe` | `overripe` | `decayed` | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| **train** | 305 | 412 | 176 | 352 | **1,245** |
| **val** | 81 | 100 | 54 | 78 | **313** |
| **test** (held-out) | 80 | 93 | 54 | 78 | **305** |
| **Total** | **466** | **605** | **284** | **508** | **1,863** |

- `validate_freshness_dataset.py --mode processed`: **VALID** (`0` corrupted images, `0` cross-split SHA-256 leakage, `0` photo-session `group_id` leakage, train imbalance ratio `2.34`).
- `manifest_sha256`: `363a2cad00b8804a297997a9c4094b9447de373f76781f5ee9dff8bfc7dadb14`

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
