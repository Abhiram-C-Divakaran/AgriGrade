# AgriGrade Apple Defect Annotation Guide

Use polygon segmentation labels compatible with Ultralytics YOLO segmentation.

Class order must match `training/apple_defects.yaml` exactly:

0. `apple`
1. `rot`
2. `mold`
3. `bruise`
4. `dark_spot`
5. `cut`
6. `crack`
7. `discoloration`
8. `pest_damage`

## Class definitions

### apple
The visible fruit body. This mask is the denominator for defect-area percentage. Exclude table, hand, packaging, shadows and unrelated objects.

### rot
Clearly decomposed or degraded tissue. Use for breakdown that is visually stronger than a cosmetic dark spot.

### mold
Visible mold/fungal-looking surface growth. Do not claim a specific fungal species or microbiological diagnosis.

### bruise
Localized impact damage without clear decomposition.

### dark_spot
A localized dark blemish that does not clearly meet the criteria for rot.

### cut
Open, sliced or punctured surface damage.

### crack
Visible skin/tissue splitting.

### discoloration
Abnormal color change not better represented by another defect class.

### pest_damage
Visible holes or feeding-like surface damage consistent with pest activity.

## Annotation rules

- Every defect-training image must contain at least one `apple` polygon.
- Add separate polygons for each visible defect region.
- Use the most specific correct class instead of duplicating the same region across several vague classes.
- Overlap is allowed only when visually justified.
- Do not guess unclear regions; mark the image for manual review.
- Do not include background, hand, leaf outside the fruit body, packaging, container or shadow in the apple mask.
- Keep original image groups together during splitting to prevent leakage.

## YOLO segmentation line format

Each line is:

`class_id x1 y1 x2 y2 x3 y3 ...`

Coordinates must be normalized to 0..1 and each polygon needs at least three points.

## Conversion & QA commands

```bash
# 1. Pre-screen & package unlabeled licensed RGB images into manageable 50-image CVAT/Labelme parts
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

# 2. Convert CVAT / COCO 1.0 polygon JSON export into Phase 3 staging (logging exclusions & ambiguous review)
python training/convert_coco_to_yolo_seg.py \
  --coco-json path/to/instances_default.json \
  --images-dir path/to/images \
  --source-name cvat_apple_defects \
  --source-url local_capture \
  --license "user-owned" \
  --mode staging \
  --quarantine-invalid

# 3. Or convert Labelme polygon JSON annotations into Phase 3 staging (or --mode processed)
python training/convert_labelme_to_yolo_seg.py \
  --input-dir path/to/labelme_annotated_apples \
  --mode staging \
  --source-name "AgriGrade Manual Polygon Set" \
  --url local_capture \
  --license "CC BY 4.0" \
  --quarantine-invalid

# 4. Audit exact per-class polygon deficits and verified-vs-target coverage
python training/defect_acquisition_plan.py

# 5. Validate YAML class mapping, image-label pairing, orphan labels, coordinates, and class-0 apple polygons
python training/validate_annotations.py --dataset data/processed/apple_defects

# 6. Render color-coded polygon previews to artifacts/annotation_previews/ for manual visual QA
python training/preview_annotations.py --dataset data/processed/apple_defects --count 50
```

> **Strict Anti-Fabrication Policy:** Never convert image-level classification labels or rectangular bounding boxes into segmentation polygons. Both `convert_coco_to_yolo_seg.py` and `convert_labelme_to_yolo_seg.py` automatically reject or quarantine (`--quarantine-invalid`) bbox-only annotations and images missing class `0` (`apple`) into `data/manifests/annotation_exclusions_<source>.csv`.

## Human Reviewer QA Checklist

1. **Foreground mask present:** Every image contains a tight `0: apple` polygon excluding hands, trays, shadows, and background.
2. **True polygon boundaries:** Polygons trace actual visible defect borders (never coarse boxes or guessed interiors).
3. **Class consistency:** Soft decomposed tissue is labeled `rot` (not `dark_spot`); visible fungal-like growth is `mold`; localized dents without breakdown are `bruise`; open slices/punctures are `cut`; skin splits are `crack`.
4. **Ambiguous images quarantined:** Any blurred, occluded, or borderline blemish is tagged `ambiguous` (routed to `data/manifests/annotation_review.csv`) rather than guessed.
5. **Visual preview sign-off:** Inspect at least 50 rendered overlays in `artifacts/annotation_previews/` before running `python training/prepare_all_data.py`.

## Common annotation QA errors & fixes

- **`missing apple foreground polygon (class 0)`:** Every image must include at least one `0: apple` polygon so affected-area percentages have a valid denominator.
- **`polygon requires at least 3 x/y points`:** Ensure your annotator exports segmentation polygons (`>= 6` coordinates after `class_id`), not 4-number detection bounding boxes.
- **`coordinate X outside 0..1`:** Coordinates must be normalized by image width/height into `[0.0, 1.0]`. Use `training/convert_labelme_to_yolo_seg.py` for automatic normalization and clamping.
- **`orphan label file without matching image` / `missing label file`:** Ensure image stems in `images/<split>/` match `.txt` stems in `labels/<split>/` one-to-one.
- **`YAML class mismatch`:** Do not reorder or rename the 9 classes in `training/apple_defects.yaml`.
