"""FS10 Figure Generation Suite (24 Non-Linear Autoencoder Components)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.common.raw_figures import (
    plot_class_balance,
    plot_clean_vs_augmented_shift,
    plot_feature_profile,
)

DATA_DIR = PROJECT_ROOT / "data" / "features" / "fs10_nonlinear_ae24"
RAW_DIR = PROJECT_ROOT / "data" / "features" / "raw_images"
RESULTS_DIR = PROJECT_ROOT / "results" / "FS10"


def _load_ae_module():
    spec = importlib.util.spec_from_file_location(
        "fs10_prep", PROJECT_ROOT / "src" / "FS10" / "0_preprocessing_pipeline.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def plot_reconstructions(val_npz: dict, save_path: Path) -> None:
    mod = _load_ae_module()
    model = mod.RawMNISTAutoencoder(latent_dim=24)
    model.load_state_dict(torch.load(DATA_DIR / "autoencoder.pt", map_location="cpu"))
    model.eval()

    imgs, labels = val_npz["raw"], val_npz["labels"]
    fig, axes = plt.subplots(2, 10, figsize=(12, 2.8), dpi=200)
    for d in range(10):
        idx = np.where(labels == d)[0][0]
        x = torch.from_numpy(imgs[idx].reshape(1, 784).astype(np.float32) / 255.0)
        with torch.no_grad():
            recon, _ = model(x)
        axes[0, d].imshow(imgs[idx], cmap="gray", vmin=0, vmax=255)
        axes[0, d].set_title(f"{d}", fontsize=10, fontweight="bold")
        axes[1, d].imshow(recon.numpy().reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        for r in range(2):
            axes[r, d].set_xticks([])
            axes[r, d].set_yticks([])
    axes[0, 0].set_ylabel("Raw", fontsize=9, fontweight="bold")
    axes[1, 0].set_ylabel("AE-24", fontsize=9, fontweight="bold")
    plt.suptitle("FS10 Autoencoder Reconstruction (784 -> 24 -> 784) on Validation Digits", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_latent_variance(config: dict, save_path: Path) -> None:
    evr = np.array(config["latent_explained_variance_ratio"]) * 100
    cum = np.cumsum(evr)
    x = np.arange(1, len(evr) + 1)
    fig, ax1 = plt.subplots(figsize=(9, 4.2), dpi=200)
    ax1.bar(x, evr, color="steelblue", alpha=0.85, label="Individual Variance (%)")
    ax1.set_xlabel("Ordered Latent Component (1..24)")
    ax1.set_ylabel("Individual Variance (%)")
    ax2 = ax1.twinx()
    ax2.plot(x, cum, color="crimson", marker="o", markersize=4, label="Cumulative Variance (%)")
    ax2.set_ylabel("Cumulative Variance (%)")
    ax1.set_title("FS10 Ordered Non-Linear Latent Variance Spectrum", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_latent_scatter(va_s: pd.DataFrame, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=200)
    sc = ax.scatter(va_s["comp_00"], va_s["comp_01"], c=va_s["label"], cmap="tab10", s=6, alpha=0.65)
    plt.colorbar(sc, ax=ax, ticks=range(10), label="Digit")
    ax.set_xlabel("comp_00 (1st Latent Axis)")
    ax.set_ylabel("comp_01 (2nd Latent Axis)")
    ax.set_title("FS10 Top-2 Non-Linear Latent Components (Validation, n=6,000)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config = json.loads((DATA_DIR / "config.json").read_text(encoding="utf-8"))
    val_npz = dict(np.load(RAW_DIR / "images_val.npz"))
    tr = pd.read_csv(DATA_DIR / "train.csv")
    tr_s = pd.read_csv(DATA_DIR / "train_scaled.csv")
    va = pd.read_csv(DATA_DIR / "val.csv")
    va_s = pd.read_csv(DATA_DIR / "val_scaled.csv")
    te = pd.read_csv(DATA_DIR / "test.csv")
    feat_cols = [c for c in tr.columns if c not in ("label", "source_idx", "is_augmented")]

    plot_reconstructions(val_npz, RESULTS_DIR / "0_original_vs_reconstructed.png")
    plot_latent_variance(config, RESULTS_DIR / "1_latent_variance_spectrum.png")
    plot_feature_profile(tr_s[tr_s["is_augmented"] == 0], feat_cols, "FS10 Mean Standardized Latent Profile (Clean Train)", RESULTS_DIR / "2_component_profile.png", clip_01=False, ylabel="Mean Standardized Value")
    plot_latent_scatter(va_s, RESULTS_DIR / "3_latent_2d_projection.png")
    plot_class_balance(tr, va, te, "FS10 Class Balance Across Splits", RESULTS_DIR / "4_class_balance.png")
    plot_clean_vs_augmented_shift(tr_s, feat_cols, "FS10 Augmentation Noise Profile (Scaled Train)", RESULTS_DIR / "5_clean_vs_augmented_shift.png")
    print(f"Saved all FS10 figures to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
