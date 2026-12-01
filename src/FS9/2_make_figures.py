"""FS9 Figure Generation Suite (Raw Quadrant Concentric Rings)."""
from __future__ import annotations

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.common.raw_figures import (
    plot_class_balance,
    plot_clean_vs_augmented_shift,
    plot_feature_profile,
)

DATA_DIR = PROJECT_ROOT / "data" / "features" / "fs9_raw_rings_hv56"
RESULTS_DIR = PROJECT_ROOT / "results" / "FS9"


def plot_geometry_map(save_path: Path) -> None:
    r, c = np.indices((28, 28))
    ring_map = np.minimum(np.minimum(r, c), np.minimum(27 - r, 27 - c))
    q_offset = np.where(r < 14, np.where(c < 14, 0, 14), np.where(c < 14, 28, 42))
    region_map = ring_map + q_offset
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=200)
    im = ax.imshow(region_map, cmap="nipy_spectral")
    ax.axhline(13.5, color="white", linewidth=2, linestyle="--")
    ax.axvline(13.5, color="white", linewidth=2, linestyle="--")
    ax.set_title("FS9 Geometry: 14 Rings x 4 Quadrants (56 Regions)", fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Region Index (0-55)")
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(DATA_DIR / "train.csv")
    tr_s = pd.read_csv(DATA_DIR / "train_scaled.csv")
    va = pd.read_csv(DATA_DIR / "val.csv")
    te = pd.read_csv(DATA_DIR / "test.csv")
    feat_cols = [c for c in tr.columns if c not in ("label", "source_idx", "is_augmented")]

    plot_geometry_map(RESULTS_DIR / "1_ring_geometry_map.png")
    plot_feature_profile(tr[tr["is_augmented"] == 0], feat_cols, "FS9 Mean Raw Intensity Profile (Clean Train)", RESULTS_DIR / "2_ring_feature_profile.png")
    plot_class_balance(tr, va, te, "FS9 Class Balance Across Splits", RESULTS_DIR / "3_class_balance.png")
    plot_clean_vs_augmented_shift(tr_s, feat_cols, "FS9 Augmentation Noise Profile (Scaled Train)", RESULTS_DIR / "4_clean_vs_augmented_shift.png")
    print(f"Saved all FS9 figures to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
