"""
Feature Space 8 (FS8) Preprocessing Pipeline:
Raw grayscale images -> 28 Vertical Half-Concentric-Ring Features
(14 concentric rings cut vertically into Left c<14 and Right c>=14).

Execution from project root:
    python src/FS8/0_preprocessing_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.raw_pipeline import ensure_shared_raw_images, normalize_and_save_feature_space

OUTPUT_DIR = PROJECT_ROOT / "data" / "features" / "fs8_raw_rings_v28"


def build_v28_projection_matrix() -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Build (784, 28) projection matrix for vertical half-concentric rings."""
    r, c = np.indices((28, 28))
    ring_map = np.minimum(np.minimum(r, c), np.minimum(27 - r, 27 - c))
    is_left = c < 14
    is_right = c >= 14

    feature_names: List[str] = (
        [f"ring_left_{k:02d}" for k in range(14)]
        + [f"ring_right_{k:02d}" for k in range(14)]
    )
    proj = np.zeros((784, 28), dtype=np.float32)
    sizes = np.zeros(28, dtype=np.int64)

    for k in range(14):
        left_mask = ((ring_map == k) & is_left).ravel()
        right_mask = ((ring_map == k) & is_right).ravel()
        sizes[k] = int(left_mask.sum())
        sizes[14 + k] = int(right_mask.sum())
        proj[left_mask, k] = 1.0 / float(sizes[k])
        proj[right_mask, 14 + k] = 1.0 / float(sizes[14 + k])

    assert sizes.sum() == 784
    return proj, feature_names, sizes


def extract_features(raw_images: np.ndarray, proj: np.ndarray) -> np.ndarray:
    """Compute mean raw pixel intensity [0, 1] per vertical half-ring."""
    flat = raw_images.reshape(len(raw_images), 784).astype(np.float32) / 255.0
    return flat @ proj


def main() -> None:
    print("=" * 72)
    print("FS8 PREPROCESSING: RAW IMAGES -> 28 VERTICAL HALF-CONCENTRIC RINGS")
    print("=" * 72)
    splits = ensure_shared_raw_images(copies=2, seed=42, val_size=0.1)
    proj, feature_names, sizes = build_v28_projection_matrix()

    train_feats = extract_features(splits["train"]["raw"], proj)
    val_feats = extract_features(splits["val"]["raw"], proj)
    test_feats = extract_features(splits["test"]["raw"], proj)

    config = {
        "feature_space": "FS8",
        "description": "Raw grayscale images -> 14 concentric rings cut vertically (Left/Right) = 28 features",
        "num_features": 28,
        "feature_names": feature_names,
        "region_pixel_counts": sizes.tolist(),
        "seed": 42,
        "copies": 2,
        "train_rows": len(train_feats),
        "val_rows": len(val_feats),
        "test_rows": len(test_feats),
    }
    readme = (
        "# FS8: Raw Vertical Half-Concentric Rings (28 Features)\n\n"
        "- `ring_left_00..13`: Left half (`c < 14`) of each concentric ring.\n"
        "- `ring_right_00..13`: Right half (`c >= 14`) of each concentric ring.\n"
        "- Values in unscaled CSVs are mean normalized raw pixel intensities in `[0, 1]`.\n"
    )
    normalize_and_save_feature_space(
        OUTPUT_DIR, feature_names, train_feats, val_feats, test_feats, splits, config, readme
    )


if __name__ == "__main__":
    main()
