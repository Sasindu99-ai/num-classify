"""Generate class-conditional feature density profile figures (FS2, FS3, FS5–FS10).

All statistics (mean and ±1 std by digit class 0–9) are computed STRICTLY on the
54,000 clean training samples (is_augmented == 0) with zero validation/test leakage.
Raw 784-pixel grids (FS1, FS4) are intentionally excluded (they use 2D spatial maps).

Outputs (300 DPI):
  - results/FS2/figures/feature_density_profile.png
  - results/FS3/figures/feature_density_profile.png
  - results/FS5/figures/feature_density_profile.png
  - results/FS6/2_ring_feature_profile_report.png
  - results/FS7/2_ring_feature_profile_report.png
  - results/FS8/2_ring_feature_profile_report.png
  - results/FS9/2_ring_feature_profile_report.png
  - results/FS10/2_component_profile_report.png
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# Distinct color + marker per digit class (matching clean publication style)
CMAP = plt.get_cmap("tab10")
COLORS = [CMAP(d) for d in range(10)]
MARKERS = ["o", "s", "^", "v", "<", ">", "o", "*", "D", "o"]
MARK_SIZES = [4.0, 3.8, 4.2, 4.2, 4.2, 4.2, 3.8, 5.2, 3.8, 3.8]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def _plot_class_curves(
    ax: plt.Axes,
    x: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    show_std: bool = False,
    xticks: np.ndarray | None = None,
    xticklabels: list[str] | None = None,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    clip_low: float | None = 0.0,
) -> None:
    for d in range(10):
        Xd = X[y == d]
        mu = Xd.mean(axis=0)
        ax.plot(
            x,
            mu,
            color=COLORS[d],
            marker=MARKERS[d],
            markersize=MARK_SIZES[d],
            linewidth=1.55,
            label=f"Digit {d}",
            alpha=0.95,
        )
        if show_std:
            sd = Xd.std(axis=0)
            lo = mu - sd if clip_low is None else np.maximum(clip_low, mu - sd)
            hi = mu + sd
            ax.fill_between(x, lo, hi, color=COLORS[d], alpha=0.11, linewidth=0)

    ax.set_title(title, color="#1F3A5F", pad=6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    if xticks is not None:
        ax.set_xticks(xticks)
    if xticklabels is not None:
        ax.set_xticklabels(xticklabels, fontsize=7.6)


def _add_shared_legend(fig: plt.Figure, ax_ref: plt.Axes, right: float = 0.895) -> None:
    handles, labels = ax_ref.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="Digit",
        title_fontsize=9.2,
        fontsize=8.3,
        loc="center left",
        bbox_to_anchor=(right + 0.008, 0.50),
        frameon=True,
        edgecolor="#CBD5E1",
    )


def _ring_mask() -> np.ndarray:
    rr, cc = np.indices((28, 28))
    return np.minimum.reduce([rr, cc, 27 - rr, 27 - cc])


def _extract_ring_means(images: np.ndarray) -> np.ndarray:
    rmask = _ring_mask()
    out = np.zeros((len(images), 14), dtype=np.float32)
    for r in range(14):
        m = rmask == r
        out[:, r] = images[:, m].mean(axis=1)
    return out


def _load_clean_csv(rel_path: str, feat_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(DATA / rel_path)
    if "is_augmented" in df.columns:
        df = df[df["is_augmented"] == 0]
    assert len(df) == 54000, f"Expected 54,000 clean rows in {rel_path}, got {len(df)}"
    return df[feat_cols].to_numpy(dtype=np.float32), df["label"].to_numpy(dtype=np.int64)


def make_fs2(X_clean: np.ndarray, y_clean: np.ndarray) -> Path:
    row_sums = X_clean.sum(axis=2)  # (54000, 28)
    col_sums = X_clean.sum(axis=1)  # (54000, 28)
    idx = np.arange(28)
    ticks = np.arange(0, 28, 3)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    _plot_class_curves(
        axes[0], idx, row_sums, y_clean,
        xticks=ticks, xticklabels=[f"{t}" for t in ticks],
        title="(a) Row Sums by Digit Class (Mean)",
        xlabel="Row Index (0 = Top, 27 = Bottom)",
        ylabel="Mean Grayscale Sum ([0, 1] scale)",
    )
    _plot_class_curves(
        axes[1], idx, col_sums, y_clean,
        xticks=ticks, xticklabels=[f"{t}" for t in ticks],
        title="(b) Column Sums by Digit Class (Mean)",
        xlabel="Column Index (0 = Left, 27 = Right)",
        ylabel="Mean Grayscale Sum ([0, 1] scale)",
    )
    fig.suptitle("FS2 (Raw 56D) — Class-Conditional Row & Column Ink Profiles (n = 54,000 Clean Train)", fontsize=11.6, fontweight="bold", color="#1F3A5F", y=0.98)
    fig.subplots_adjust(left=0.065, right=0.885, top=0.83, bottom=0.14, wspace=0.22)
    _add_shared_legend(fig, axes[0], right=0.885)
    out = RESULTS / "FS2" / "figures" / "feature_density_profile.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fs3(X_clean: np.ndarray, y_clean: np.ndarray) -> Path:
    rings = _extract_ring_means(X_clean)
    x = np.arange(14)
    lbls = [f"R{i:02d}" for i in range(14)]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    _plot_class_curves(
        axes[0], x, rings, y_clean, show_std=False,
        xticks=x, xticklabels=lbls,
        title="(a) Concentric Ring Density (Mean Only)",
        xlabel="Ring Index (R00 = Border, R13 = Center 2×2)",
        ylabel="Mean Grayscale Intensity",
    )
    _plot_class_curves(
        axes[1], x, rings, y_clean, show_std=True,
        xticks=x, xticklabels=lbls,
        title="(b) Concentric Ring Density (Mean ± 1 Std)",
        xlabel="Ring Index (R00 = Border, R13 = Center 2×2)",
        ylabel="Mean Grayscale Intensity",
    )
    fig.suptitle("FS3 (Raw 14D) — Class-Conditional Concentric Ring Density Profiles (n = 54,000 Clean Train)", fontsize=11.6, fontweight="bold", color="#1F3A5F", y=0.98)
    fig.subplots_adjust(left=0.065, right=0.885, top=0.83, bottom=0.14, wspace=0.22)
    _add_shared_legend(fig, axes[0], right=0.885)
    out = RESULTS / "FS3" / "figures" / "feature_density_profile.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fs5() -> Path:
    ct = np.load(DATA / "contour" / "contour_train.npz")
    mask = ct["is_augmented"] == 0
    imgs = ct["images"][mask].astype(np.float32)
    # Normalize 0/255 binary contours to 0/1 edge counts if needed
    if imgs.max() > 1.5:
        imgs = imgs / 255.0
    y = ct["labels"][mask]
    assert len(imgs) == 54000, f"Expected 54,000 clean contour images, got {len(imgs)}"

    row_cnt = imgs.sum(axis=2)
    col_cnt = imgs.sum(axis=1)
    idx = np.arange(28)
    ticks = np.arange(0, 28, 3)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    _plot_class_curves(
        axes[0], idx, row_cnt, y,
        xticks=ticks, xticklabels=[f"{t}" for t in ticks],
        title="(a) Contour Row Edge Counts (Mean)",
        xlabel="Row Index (0 = Top, 27 = Bottom)",
        ylabel="Mean Edge Pixels per Row",
    )
    _plot_class_curves(
        axes[1], idx, col_cnt, y,
        xticks=ticks, xticklabels=[f"{t}" for t in ticks],
        title="(b) Contour Column Edge Counts (Mean)",
        xlabel="Column Index (0 = Left, 27 = Right)",
        ylabel="Mean Edge Pixels per Column",
    )
    fig.suptitle("FS5 (Contour 56D) — Class-Conditional Row & Column Edge-Count Profiles (n = 54,000 Clean Train)", fontsize=11.6, fontweight="bold", color="#1F3A5F", y=0.98)
    fig.subplots_adjust(left=0.065, right=0.885, top=0.83, bottom=0.14, wspace=0.22)
    _add_shared_legend(fig, axes[0], right=0.885)
    out = RESULTS / "FS5" / "figures" / "feature_density_profile.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fs6() -> Path:
    cols = [f"ring_{i:02d}" for i in range(14)]
    X, y = _load_clean_csv("features/contour_rings14/train.csv", cols)
    x = np.arange(14)
    lbls = [f"R{i:02d}" for i in range(14)]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    _plot_class_curves(
        axes[0], x, X, y, show_std=False,
        xticks=x, xticklabels=lbls,
        title="(a) Contour Ring Density (Mean Only)",
        xlabel="Ring Index (R00 = Border, R13 = Center 2×2)",
        ylabel="Mean Contour Edge Density",
    )
    _plot_class_curves(
        axes[1], x, X, y, show_std=True,
        xticks=x, xticklabels=lbls,
        title="(b) Contour Ring Density (Mean ± 1 Std)",
        xlabel="Ring Index (R00 = Border, R13 = Center 2×2)",
        ylabel="Mean Contour Edge Density",
    )
    fig.suptitle("FS6 (Contour 14D) — Class-Conditional Concentric Ring Density Profiles (n = 54,000 Clean Train)", fontsize=11.6, fontweight="bold", color="#1F3A5F", y=0.98)
    fig.subplots_adjust(left=0.065, right=0.885, top=0.83, bottom=0.14, wspace=0.22)
    _add_shared_legend(fig, axes[0], right=0.885)
    out = RESULTS / "FS6" / "2_ring_feature_profile_report.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fs7() -> Path:
    top_cols = [f"ring_top_{i:02d}" for i in range(14)]
    bot_cols = [f"ring_bot_{i:02d}" for i in range(14)]
    X, y = _load_clean_csv("features/fs7_raw_rings_h28/train.csv", top_cols + bot_cols)
    x = np.arange(14)
    lbls = [f"R{i:02d}" for i in range(14)]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    _plot_class_curves(
        axes[0], x, X[:, :14], y, show_std=False,
        xticks=x, xticklabels=lbls,
        title="(a) Top Half-Rings (r < 14, Mean)",
        xlabel="Ring Index (R00 = Border, R13 = Center)",
        ylabel="Mean Grayscale Intensity",
    )
    _plot_class_curves(
        axes[1], x, X[:, 14:], y, show_std=False,
        xticks=x, xticklabels=lbls,
        title="(b) Bottom Half-Rings (r ≥ 14, Mean)",
        xlabel="Ring Index (R00 = Border, R13 = Center)",
        ylabel="Mean Grayscale Intensity",
    )
    fig.suptitle("FS7 (Raw H-Half 28D) — Vertical Symmetry-Breaking Ring Profiles (n = 54,000 Clean Train)", fontsize=11.6, fontweight="bold", color="#1F3A5F", y=0.98)
    fig.subplots_adjust(left=0.065, right=0.885, top=0.83, bottom=0.14, wspace=0.22)
    _add_shared_legend(fig, axes[0], right=0.885)
    out = RESULTS / "FS7" / "2_ring_feature_profile_report.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fs8() -> Path:
    left_cols = [f"ring_left_{i:02d}" for i in range(14)]
    right_cols = [f"ring_right_{i:02d}" for i in range(14)]
    X, y = _load_clean_csv("features/fs8_raw_rings_v28/train.csv", left_cols + right_cols)
    x = np.arange(14)
    lbls = [f"R{i:02d}" for i in range(14)]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    _plot_class_curves(
        axes[0], x, X[:, :14], y, show_std=False,
        xticks=x, xticklabels=lbls,
        title="(a) Left Half-Rings (c < 14, Mean)",
        xlabel="Ring Index (R00 = Border, R13 = Center)",
        ylabel="Mean Grayscale Intensity",
    )
    _plot_class_curves(
        axes[1], x, X[:, 14:], y, show_std=False,
        xticks=x, xticklabels=lbls,
        title="(b) Right Half-Rings (c ≥ 14, Mean)",
        xlabel="Ring Index (R00 = Border, R13 = Center)",
        ylabel="Mean Grayscale Intensity",
    )
    fig.suptitle("FS8 (Raw V-Half 28D) — Horizontal Symmetry-Breaking Ring Profiles (n = 54,000 Clean Train)", fontsize=11.6, fontweight="bold", color="#1F3A5F", y=0.98)
    fig.subplots_adjust(left=0.065, right=0.885, top=0.83, bottom=0.14, wspace=0.22)
    _add_shared_legend(fig, axes[0], right=0.885)
    out = RESULTS / "FS8" / "2_ring_feature_profile_report.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fs9() -> Path:
    quads = [("tl", "Top-Left (TL)"), ("tr", "Top-Right (TR)"), ("bl", "Bottom-Left (BL)"), ("br", "Bottom-Right (BR)")]
    all_cols = [f"ring_{q}_{i:02d}" for q, _ in quads for i in range(14)]
    X, y = _load_clean_csv("features/fs9_raw_rings_hv56/train.csv", all_cols)
    x = np.arange(14)
    lbls = [f"R{i:02d}" for i in range(14)]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 5.9))
    for k, (ax, (_, qtitle)) in enumerate(zip(axes.flat, quads)):
        _plot_class_curves(
            ax, x, X[:, k * 14:(k + 1) * 14], y, show_std=False,
            xticks=x, xticklabels=lbls,
            title=f"{qtitle} Quadrant (Mean)",
            xlabel="Ring Index (R00 = Border, R13 = Center)" if k >= 2 else "",
            ylabel="Mean Intensity" if k % 2 == 0 else "",
        )
    fig.suptitle("FS9 (Raw Quadrant Rings 56D) — Four-Quadrant Class-Conditional Profiles (n = 54,000 Clean Train)", fontsize=11.6, fontweight="bold", color="#1F3A5F", y=0.98)
    fig.subplots_adjust(left=0.065, right=0.885, top=0.89, bottom=0.09, wspace=0.18, hspace=0.34)
    _add_shared_legend(fig, axes[0, 0], right=0.885)
    out = RESULTS / "FS9" / "2_ring_feature_profile_report.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fs10() -> Path:
    cols = [f"comp_{i:02d}" for i in range(12)]
    X, y = _load_clean_csv("features/fs10_nonlinear_ae24/train.csv", cols)
    x = np.arange(12)
    lbls = [f"C{i:02d}" for i in range(12)]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    _plot_class_curves(
        axes[0], x, X, y, show_std=False,
        xticks=x, xticklabels=lbls,
        title="(a) Top 12 Ordered AE+PCA Components (Mean)",
        xlabel="Orthogonal Latent Component Index",
        ylabel="Mean Latent Activation",
        clip_low=None,
    )
    _plot_class_curves(
        axes[1], x, X, y, show_std=True,
        xticks=x, xticklabels=lbls,
        title="(b) Top 12 Components (Mean ± 1 Std)",
        xlabel="Orthogonal Latent Component Index",
        ylabel="Mean Latent Activation",
        clip_low=None,
    )
    fig.suptitle("FS10 (Deep AE + PCA 24D) — Class-Conditional Latent Component Profiles (n = 54,000 Clean Train)", fontsize=11.6, fontweight="bold", color="#1F3A5F", y=0.98)
    fig.subplots_adjust(left=0.065, right=0.885, top=0.83, bottom=0.14, wspace=0.22)
    _add_shared_legend(fig, axes[0], right=0.885)
    out = RESULTS / "FS10" / "2_component_profile_report.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    cp = np.load(DATA / "processed" / "clean_partitions.npz")
    X_clean = cp["X_train_clean"]
    y_clean = cp["y_train_clean"]

    outs = [
        make_fs2(X_clean, y_clean),
        make_fs3(X_clean, y_clean),
        make_fs5(),
        make_fs6(),
        make_fs7(),
        make_fs8(),
        make_fs9(),
        make_fs10(),
    ]
    for p in outs:
        print(f"[OK] {p.relative_to(ROOT).as_posix():52s} | {p.stat().st_size/1024:6.1f} KB")


if __name__ == "__main__":
    main()
