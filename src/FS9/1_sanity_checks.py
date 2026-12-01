"""FS9 Sanity Checks: Raw Quadrant Concentric Rings (56 features)."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.common.raw_sanity import run_common_sanity_checks

DATA_DIR = PROJECT_ROOT / "data" / "features" / "fs9_raw_rings_hv56"


def recompute_hv56(images: np.ndarray) -> np.ndarray:
    r, c = np.indices((28, 28))
    ring_map = np.minimum(np.minimum(r, c), np.minimum(27 - r, 27 - c))
    quads = [(r < 14) & (c < 14), (r < 14) & (c >= 14), (r >= 14) & (c < 14), (r >= 14) & (c >= 14)]
    out = np.zeros((len(images), 56), dtype=np.float32)
    imgs_f = images.astype(np.float32) / 255.0
    for q_idx, q_mask in enumerate(quads):
        for k in range(14):
            out[:, q_idx * 14 + k] = imgs_f[:, (ring_map == k) & q_mask].mean(axis=1)
    return out


if __name__ == "__main__":
    ones_feats = recompute_hv56(np.full((1, 28, 28), 255, dtype=np.uint8))
    assert np.allclose(ones_feats, 1.0), "All-ones image must yield 1.0 for all 56 features"
    run_common_sanity_checks("FS9", DATA_DIR, 56, recompute_hv56)
