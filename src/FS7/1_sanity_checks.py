"""FS7 Sanity Checks: Raw Horizontal Half-Concentric Rings (28 features)."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.common.raw_sanity import run_common_sanity_checks

DATA_DIR = PROJECT_ROOT / "data" / "features" / "fs7_raw_rings_h28"


def recompute_h28(images: np.ndarray) -> np.ndarray:
    r, c = np.indices((28, 28))
    ring_map = np.minimum(np.minimum(r, c), np.minimum(27 - r, 27 - c))
    out = np.zeros((len(images), 28), dtype=np.float32)
    imgs_f = images.astype(np.float32) / 255.0
    for k in range(14):
        out[:, k] = imgs_f[:, (ring_map == k) & (r < 14)].mean(axis=1)
        out[:, 14 + k] = imgs_f[:, (ring_map == k) & (r >= 14)].mean(axis=1)
    return out


if __name__ == "__main__":
    # Verify all-ones image -> 1.0 across all 28 features
    ones_feats = recompute_h28(np.full((1, 28, 28), 255, dtype=np.uint8))
    assert np.allclose(ones_feats, 1.0), "All-ones image must yield 1.0 for all 28 features"
    run_common_sanity_checks("FS7", DATA_DIR, 28, recompute_h28)
