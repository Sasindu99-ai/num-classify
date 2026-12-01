"""
Feature Space 9 (FS9) Preprocessing Pipeline:
Raw grayscale images -> 56 Quadrant Concentric-Ring Features
(14 concentric rings cut horizontally and vertically into TL, TR, BL, BR).

Execution from project root:
    python src/FS9/0_preprocessing_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.raw_pipeline import ensure_shared_raw_images, normalize_and_save_feature_space

OUTPUT_DIR = PROJECT_ROOT / "data" / "features" / "fs9_raw_rings_hv56"


def build_hv56_projection_matrix() -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Build (784, 56) projection matrix for quadrant concentric rings."""
    r, c = np.indices((28, 28))
    ring_map = np.minimum(np.minimum(r, c), np.minimum(27 - r, 27 - c))
    quads = [
        ("tl", (r < 14) & (c < 14)),
        ("tr", (r < 14) & (c >= 14)),
        ("bl", (r >= 14) & (c < 14)),
        ("br", (r >= 14) & (c >= 14)),
    ]

    feature_names: List[str] = []
    for qname, _ in quads:
        feature_names.extend([f"ring_{qname}_{k:02d}" for k in range(14)])

    proj = np.zeros((784, 56), dtype=np.float32)
    sizes = np.zeros(56, dtype=np.int64)

    for q_idx, (_, q_mask) in enumerate(quads):
        for k in range(14):
            col = q_idx * 14 + k
            mask = ((ring_map == k) & q_mask).ravel()
            sizes[col] = int(mask.sum())
            proj[mask, col] = 1.0 / float(sizes[col])

    assert sizes.sum() == 784
    return proj, feature_names, sizes


def extract_features(raw_images: np.ndarray, proj: np.ndarray) -> np.ndarray:
    """Compute mean raw pixel intensity [0, 1] per quadrant-ring."""
    flat = raw_images.reshape(len(raw_images), 784).astype(np.float32) / 255.0
    return flat @ proj


def main() -> None:
    print("=" * 72)
    print("FS9 PREPROCESSING: RAW IMAGES -> 56 QUADRANT CONCENTRIC RINGS")
    print("=" * 72)
    splits = ensure_shared_raw_images(copies=2, seed=42, val_size=0.1)
    proj, feature_names, sizes = build_hv56_projection_matrix()

    train_feats = extract_features(splits["train"]["raw"], proj)
    val_feats = extract_features(splits["val"]["raw"], proj)
    test_feats = extract_features(splits["test"]["raw"], proj)

    config = {
        "feature_space": "FS9",
        "description": "Raw grayscale images -> 14 concentric rings cut H+V into 4 quadrants = 56 features",
        "num_features": 56,
        "feature_names": feature_names,
        "region_pixel_counts": sizes.tolist(),
        "seed": 42,
        "copies": 2,
        "train_rows": len(train_feats),
        "val_rows": len(val_feats),
        "test_rows": len(test_feats),
    }
    readme = (
        "# FS9: Raw Quadrant Concentric Rings (56 Features)\n\n"
        "- `ring_tl_00..13`: Top-Left (`r < 14, c < 14`)\n"
        "- `ring_tr_00..13`: Top-Right (`r < 14, c >= 14`)\n"
        "- `ring_bl_00..13`: Bottom-Left (`r >= 14, c < 14`)\n"
        "- `ring_br_00..13`: Bottom-Right (`r >= 14, c >= 14`)\n"
        "- Values in unscaled CSVs are mean normalized raw pixel intensities in `[0, 1]`.\n"
    )
    normalize_and_save_feature_space(
        OUTPUT_DIR, feature_names, train_feats, val_feats, test_feats, splits, config, readme
    )


if __name__ == "__main__":
    main()
