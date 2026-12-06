# AgriGrade Apple Freshness Label Guide

These labels describe visible condition only. They do not diagnose a pathogen or guarantee internal quality.

## fresh
- Healthy-looking surface and structure.
- No visible decay or mold-like growth.
- Minimal discoloration or shriveling.

## ripe
- Mature appearance suitable for normal consumption.
- Normal color development for the apple variety.
- No significant visible deterioration.

## overripe
- Advanced maturity with declining quality.
- May show wrinkling, softness-related appearance, strong browning or surface aging.
- Must not be used when clear decomposition or mold-like growth is visible.

## decayed
- Visible rot, mold-like growth, tissue breakdown, severe lesions or decomposition.
- Use for obviously spoiled/rotten appearance.

## Labeling rules
1. If a source label maps clearly to one category, normalize it.
2. If the meaning is ambiguous, set `needs_review` rather than guessing.
3. Keep augmented/derived versions grouped with the same original image ID.
4. Do not place near-identical images across train/validation/test.
5. Maintain a completely held-out real-world phone-photo test set.

## Manual review queue workflow
1. Run `python training/normalize_labels.py`.
2. Open `data/manifests/label_review.csv` to inspect every image whose source label was blank or ambiguous (e.g., `good`, `bad`, `mixed`, `unripe`).
3. For each reviewed image, fill `suggested_label` with one canonical class (`fresh`, `ripe`, `overripe`, or `decayed`) and change `review_status` from `pending` to `resolved`.
4. Re-run `python training/normalize_labels.py` to apply the human-approved labels back into `data/manifests/apple_dataset_manifest.csv` without overwriting unreviewed entries.
