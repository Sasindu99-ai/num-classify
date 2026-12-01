"""FS7 Figure Generation Suite (Raw Horizontal Half-Concentric Rings)."""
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
    plot_original_vs_augmented,
)

DATA_DIR = PROJECT_ROOT / "data" / "features" / "fs7_raw_rings_h28"
RAW_DIR = PROJECT_ROOT / "data" / "features" / "raw_images"
RESULTS_DIR = PROJECT_ROOT / "results" / "FS7"


def plot_geometry_map(save_path: Path) -> None:
    r, c = np.indices((28, 28))
    ring_map = np.minimum(np.minimum(r, c), np.minimum(27 - r, 27 - c))
    region_map = np.where(r < 14, ring_map, 14 + ring_map)
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=200)
    im = ax.imshow(region_map, cmap="tab20")
    ax.axhline(13.5, color="white", linewidth=2, linestyle="--")
    ax.set_title("FS7 Geometry: 14 Rings Split Horizontally (28 Regions)", fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Region Index (0-13 Top, 14-27 Bottom)")
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_tr = dict(np.load(RAW_DIR / "images_train.npz"))
    tr = pd.read_csv(DATA_DIR / "train.csv")
    tr_s = pd.read_csv(DATA_DIR / "train_scaled.csv")
    va = pd.read_csv(DATA_DIR / "val.csv")
    te = pd.read_csv(DATA_DIR / "test.csv")
    feat_cols = [c for c in tr.columns if c not in ("label", "source_idx", "is_augmented")]

    plot_original_vs_augmented(raw_tr, "FS7 Raw Training Augmentation (Digits 0-9)", RESULTS_DIR / "0_original_vs_augmented.png")
    plot_geometry_map(RESULTS_DIR / "1_ring_geometry_map.png")
    plot_feature_profile(tr[tr["is_augmented"] == 0], feat_cols, "FS7 Mean Raw Intensity Profile (Clean Train)", RESULTS_DIR / "2_ring_feature_profile.png")
    plot_class_balance(tr, va, te, "FS7 Class Balance Across Splits", RESULTS_DIR / "3_class_balance.png")
    plot_clean_vs_augmented_shift(tr_s, feat_cols, "FS7 Augmentation Noise Profile (Scaled Train)", RESULTS_DIR / "4_clean_vs_augmented_shift.png")
    print(f"Saved all FS7 figures to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
