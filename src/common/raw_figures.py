"""
Shared Figure Generation Helpers for FS7, FS8, FS9, and FS10.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_original_vs_augmented(raw_npz: dict, title: str, save_path: Path) -> None:
    """10 digits x 3 columns (Original, Aug Copy 1, Aug Copy 2)."""
    imgs = raw_npz["raw"]
    labels = raw_npz["labels"]
    src = raw_npz["source_idx"]
    is_aug = raw_npz["is_augmented"]

    fig, axes = plt.subplots(10, 3, figsize=(6.5, 16), dpi=200)
    for digit in range(10):
        orig_idx = np.where((labels == digit) & (is_aug == 0))[0][0]
        s_idx = src[orig_idx]
        aug_idx = np.where((src == s_idx) & (is_aug == 1))[0]

        axes[digit, 0].imshow(imgs[orig_idx], cmap="gray", vmin=0, vmax=255)
        axes[digit, 0].set_ylabel(f"Digit {digit}", fontsize=10, fontweight="bold", rotation=0, labelpad=22, va="center")
        if digit == 0:
            axes[digit, 0].set_title("Original", fontsize=10, fontweight="bold")
        for c_i in range(2):
            if c_i < len(aug_idx):
                axes[digit, c_i + 1].imshow(imgs[aug_idx[c_i]], cmap="gray", vmin=0, vmax=255)
            if digit == 0:
                axes[digit, c_i + 1].set_title(f"Aug Copy {c_i + 1}", fontsize=10, fontweight="bold")
        for col in range(3):
            axes[digit, col].set_xticks([])
            axes[digit, col].set_yticks([])

    plt.suptitle(title, fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_profile(
    df_clean: pd.DataFrame,
    feat_cols: List[str],
    title: str,
    save_path: Path,
    clip_01: bool = True,
    ylabel: str = "Mean Raw Intensity",
) -> None:
    """
    3-panel feature profile figure matching FS6:
      1. Top: Mean feature heatmap (10 digits x N features)
      2. Middle: Density/activation profiles by digit class (Mean Only)
      3. Bottom: Density/activation profiles by digit class (Mean +/- 1 Std)
    """
    grouped = df_clean.groupby("label")[feat_cols].mean()
    grouped_std = df_clean.groupby("label")[feat_cols].std()
    n_feats = len(feat_cols)
    xs = np.arange(n_feats)
    fig_w = max(13, n_feats * 0.30)

    fig, (ax_heat, ax_line_mean, ax_line_std) = plt.subplots(
        3, 1, figsize=(fig_w, 15), dpi=250, gridspec_kw={"height_ratios": [1.0, 1.1, 1.1]}
    )

    # 1. Heatmap
    heat_vals = grouped.to_numpy()
    cax = ax_heat.imshow(heat_vals, cmap="viridis", aspect="auto")
    fig.colorbar(cax, ax=ax_heat, orientation="vertical", label=ylabel, pad=0.02)
    ax_heat.set_title(f"{title} — Heatmap", fontsize=12, fontweight="bold")
    ax_heat.set_ylabel("Digit Class", fontsize=11, fontweight="bold")
    ax_heat.set_yticks(range(10))
    ax_heat.set_yticklabels(range(10))

    if n_feats <= 28:
        vmax = heat_vals.max()
        vmin = heat_vals.min()
        thresh = vmin + 0.55 * (vmax - vmin)
        for d in range(10):
            for k in range(n_feats):
                val = heat_vals[d, k]
                color = "white" if val < thresh else "black"
                ax_heat.text(k, d, f"{val:.2f}", ha="center", va="center", color=color, fontsize=6.5)

    step = 2 if n_feats > 32 else 1
    xticks = np.arange(0, n_feats, step)
    ax_heat.set_xticks(xticks)
    ax_heat.set_xticklabels([feat_cols[i] for i in xticks], rotation=50, ha="right", fontsize=7.5)

    # 2 & 3. Line Profiles: Mean Only & Mean +/- 1 Std
    markers = ["o", "s", "^", "v", "<", ">", "p", "*", "D", "h"]
    sub_titles = [
        (ax_line_mean, False, f"{title} — Density Profiles by Digit Class (Mean Only)"),
        (ax_line_std, True, f"{title} — Density Profiles by Digit Class (Mean ± 1 Std)"),
    ]
    for ax_line, show_std, sub_title in sub_titles:
        for digit in range(10):
            mean_vals = grouped.iloc[digit].to_numpy()
            (line,) = ax_line.plot(
                xs, mean_vals, label=f"Digit {digit}", marker=markers[digit],
                markersize=4.5, linewidth=1.7, alpha=0.85
            )
            if show_std:
                std_vals = grouped_std.iloc[digit].to_numpy()
                lo = np.clip(mean_vals - std_vals, 0.0, 1.0) if clip_01 else (mean_vals - std_vals)
                hi = np.clip(mean_vals + std_vals, 0.0, 1.0) if clip_01 else (mean_vals + std_vals)
                ax_line.fill_between(xs, lo, hi, color=line.get_color(), alpha=0.12)

        ax_line.set_title(sub_title, fontsize=12, fontweight="bold")
        ax_line.set_ylabel(ylabel, fontsize=11)
        ax_line.set_xticks(xticks)
        ax_line.set_xticklabels([feat_cols[i] for i in xticks], rotation=50, ha="right", fontsize=7.5)
        ax_line.grid(True, linestyle="--", alpha=0.5)
        ax_line.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Digit", frameon=True)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_class_balance(tr_df: pd.DataFrame, va_df: pd.DataFrame, te_df: pd.DataFrame, title: str, save_path: Path) -> None:
    """Grouped bar chart of class proportions across clean train, aug train, val, and test."""
    tr_clean = tr_df[tr_df["is_augmented"] == 0]["label"].value_counts(normalize=True).sort_index() * 100
    tr_all = tr_df["label"].value_counts(normalize=True).sort_index() * 100
    va_c = va_df["label"].value_counts(normalize=True).sort_index() * 100
    te_c = te_df["label"].value_counts(normalize=True).sort_index() * 100

    x = np.arange(10)
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=200)
    ax.bar(x - 1.5 * w, tr_clean.values, w, label="Train Clean (54k)")
    ax.bar(x - 0.5 * w, tr_all.values, w, label="Train Full (162k)")
    ax.bar(x + 0.5 * w, va_c.values, w, label="Val (6k)")
    ax.bar(x + 1.5 * w, te_c.values, w, label="Test (10k)")
    ax.axhline(10.0, color="gray", linestyle="--", linewidth=0.9, label="Uniform 10%")
    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in range(10)])
    ax.set_xlabel("Digit Class")
    ax.set_ylabel("Share (%)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(ncol=3, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_clean_vs_augmented_shift(tr_df_scaled: pd.DataFrame, feat_cols: List[str], title: str, save_path: Path) -> None:
    """Compare mean & std of standardized features between clean (0) and augmented (1) training rows."""
    clean = tr_df_scaled[tr_df_scaled["is_augmented"] == 0][feat_cols]
    aug = tr_df_scaled[tr_df_scaled["is_augmented"] == 1][feat_cols]
    mean_diff = (aug.mean() - clean.mean()).to_numpy()
    std_ratio = (aug.std() / (clean.std() + 1e-8)).to_numpy()

    x = np.arange(len(feat_cols))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(10, len(feat_cols) * 0.24), 6.0), dpi=200, sharex=True)
    ax1.bar(x, mean_diff, color="steelblue")
    ax1.axhline(0.0, color="black", linewidth=0.8)
    ax1.set_ylabel("Mean Shift (Aug - Clean)")
    ax1.set_title(title, fontsize=12, fontweight="bold")

    ax2.bar(x, std_ratio, color="darkorange")
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    ax2.set_ylabel("Std Ratio (Aug / Clean)")
    step = 2 if len(feat_cols) > 30 else 1
    xticks = np.arange(0, len(feat_cols), step)
    ax2.set_xticks(xticks)
    ax2.set_xticklabels([feat_cols[i] for i in xticks], rotation=60, ha="right", fontsize=7.5)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
