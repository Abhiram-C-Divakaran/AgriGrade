# AgriGrade Apple dataset layout

Large datasets and trained weights are intentionally **not committed to Git**.

## Freshness classification

Place original Apple images here before preparation:

```text
data/raw/apple_freshness/
├── fresh/
├── ripe/
├── overripe/
└── decayed/
```

Then validate and prepare splits:

```bash
python training/validate_freshness_dataset.py --mode raw
python training/prepare_classifier_dataset.py
python training/validate_freshness_dataset.py --mode processed
```

The preparation script removes exact and visually identical duplicates before splitting (`70% / 15% / 15%`, seed `42`). The validation script checks class balance, corrupted images, missing splits, and cross-split SHA-256 leakage.

## Defect segmentation

Use YOLO segmentation annotations, not only classification labels.

Prepared layout:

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

Classes are defined in `training/apple_defects.yaml`:

1. apple
2. rot
3. mold
4. bruise
5. dark_spot
6. cut
7. crack
8. discoloration
9. pest_damage

Every labeled image should contain one polygon for the visible apple surface (`apple`, class `0`) and polygons for every visible defect. Each `.txt` label line follows the normalized YOLO segmentation format:

```text
<class_id> <x1> <y1> <x2> <y2> <x3> <y3> ...
```

where all `(x, y)` coordinates are normalized floats in `[0.0, 1.0]`. The inference service divides the non-overlapping union of defect-mask pixels inside the apple mask by the apple-mask pixels to estimate affected surface percentage.

Validate the prepared YOLO segmentation dataset before training:

```bash
python training/validate_defects_dataset.py
# Or require a non-empty held-out test split:
python training/validate_defects_dataset.py --require-test
```

## Dataset rules

- Split original images before augmentation.
- Do not place rotated/cropped versions of one original across different splits.
- Keep dataset source/license metadata outside the image folders, ideally in a CSV manifest.
- Maintain a separate real-world phone-photo test set that is never used for training.
- Include healthy, mildly defective, severely rotten, moldy, bruised, low-light, bright-light and non-white-background examples.
