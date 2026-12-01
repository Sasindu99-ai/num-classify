"""
Shared Sanity Check Runner for FS7, FS8, FS9 (Raw Ring Splits) and FS10 (Non-Linear AE).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_IMAGES_DIR = PROJECT_ROOT / "data" / "features" / "raw_images"


def run_common_sanity_checks(
    fs_name: str,
    data_dir: Path,
    expected_features: int,
    recompute_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> None:
    print("=" * 72)
    print(f"{fs_name} SANITY CHECKS ({data_dir.name})")
    print("=" * 72)

    config = json.loads((data_dir / "config.json").read_text(encoding="utf-8"))
    assert config["num_features"] == expected_features, f"Expected {expected_features} features"

    tr = pd.read_csv(data_dir / "train.csv")
    va = pd.read_csv(data_dir / "val.csv")
    te = pd.read_csv(data_dir / "test.csv")
    tr_s = pd.read_csv(data_dir / "train_scaled.csv")
    va_s = pd.read_csv(data_dir / "val_scaled.csv")
    te_s = pd.read_csv(data_dir / "test_scaled.csv")

    assert len(tr) == 162000, f"Expected 162000 train rows, got {len(tr)}"
    assert len(va) == 6000, f"Expected 6000 val rows, got {len(va)}"
    assert len(te) == 10000, f"Expected 10000 test rows, got {len(te)}"

    feat_cols = [c for c in tr.columns if c not in ("label", "source_idx", "is_augmented")]
    assert len(feat_cols) == expected_features

    # 1. No NaN / Inf
    for name, df in [("train", tr), ("val", va), ("test", te), ("train_s", tr_s), ("val_s", va_s), ("test_s", te_s)]:
        vals = df[feat_cols].to_numpy()
        assert np.isfinite(vals).all(), f"Non-finite values in {name}"
    print("[PASS] 1. Row counts, column counts, and finite values verified.")

    # 2. Leakage & split integrity
    assert (va["is_augmented"] == 0).all(), "Validation must not be augmented"
    assert (te["is_augmented"] == 0).all(), "Test must not be augmented"
    tr_clean_src = set(tr.loc[tr["is_augmented"] == 0, "source_idx"].tolist())
    tr_aug_src = set(tr.loc[tr["is_augmented"] == 1, "source_idx"].tolist())
    va_src = set(va["source_idx"].tolist())
    assert len(tr_clean_src) == 54000
    assert tr_aug_src == tr_clean_src, "Augmented source_idx must match clean train source_idx"
    assert tr_clean_src.isdisjoint(va_src), "Train/Val source_idx overlap detected!"
    print("[PASS] 2. Anti-leakage & split integrity verified (0 overlap).")

    # 3. StandardScaler integrity
    scaler = joblib.load(data_dir / "scaler.joblib")
    active = scaler.var_ > 1e-12
    tr_s_vals = tr_s[feat_cols].to_numpy()
    means = tr_s_vals[:, active].mean(axis=0)
    stds = tr_s_vals[:, active].std(axis=0)
    assert np.allclose(means, 0.0, atol=1e-4), f"Scaled train mean not 0: max={np.abs(means).max()}"
    assert np.allclose(stds, 1.0, atol=1e-3), f"Scaled train std not 1: max diff={np.abs(stds - 1.0).max()}"
    print(f"[PASS] 3. StandardScaler integrity verified ({active.sum()}/{expected_features} active features).")

    # 4. Class balance
    for name, df in [("train_clean", tr[tr["is_augmented"] == 0]), ("val", va), ("test", te)]:
        counts = df["label"].value_counts(normalize=True)
        assert (counts > 0.08).all() and (counts < 0.12).all(), f"Class imbalance in {name}"
    print("[PASS] 4. Class balance (~10% per digit) verified across splits.")

    # 5. Independent feature recomputation on val sample
    if recompute_fn is not None:
        val_npz = np.load(RAW_IMAGES_DIR / "images_val.npz")
        sample_imgs = val_npz["raw"][:200]
        recomp = recompute_fn(sample_imgs)
        saved = va[feat_cols].to_numpy()[:200]
        max_err = float(np.abs(recomp - saved).max())
        assert max_err < 1e-4, f"Recomputation mismatch: max_err={max_err}"
        print(f"[PASS] 5. Independent recomputation on 200 val samples matched (max_err={max_err:.2e}).")

    print(f"ALL {fs_name} SANITY CHECKS PASSED!\n")
