"""
Shared Raw-Image Loading, Splitting, Augmentation, and Feature Saving Utilities
for Feature Spaces FS7, FS8, FS9, and FS10 (Raw MNIST images only, no contours).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SHARED_IMAGES_DIR = PROJECT_ROOT / "data" / "features" / "raw_images"


def load_raw_train_data(
    raw_train_path: Path = RAW_DATA_DIR / "mnist_train.csv",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load raw MNIST training CSV (60,000 x 28 x 28 uint8)."""
    if not raw_train_path.is_file():
        raise FileNotFoundError(f"Raw training file not found at: {raw_train_path}")

    print(f"[Load] Reading raw training CSV: {raw_train_path}")
    t0 = time.time()
    df = pd.read_csv(raw_train_path)
    if df.shape != (60000, 785):
        raise ValueError(f"Expected shape (60000, 785), got {df.shape}")

    labels = df.iloc[:, 0].to_numpy(dtype=np.int64)
    pixels = df.iloc[:, 1:].to_numpy(dtype=np.uint8)
    images = pixels.reshape(-1, 28, 28)
    source_idx = np.arange(len(df), dtype=np.int64)
    print(f"       Loaded {len(df):,} images in {time.time() - t0:.2f}s")
    return images, labels, source_idx


def load_raw_test_data(
    raw_test_path: Path = RAW_DATA_DIR / "mnist_test.csv",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load raw MNIST test CSV (10,000 x 28 x 28 uint8), never augmented."""
    if not raw_test_path.is_file():
        raise FileNotFoundError(f"Raw test file not found at: {raw_test_path}")

    print(f"[Load] Reading raw test CSV: {raw_test_path}")
    df = pd.read_csv(raw_test_path)
    if df.shape != (10000, 785):
        raise ValueError(f"Expected shape (10000, 785), got {df.shape}")

    labels = df.iloc[:, 0].to_numpy(dtype=np.int64)
    images = df.iloc[:, 1:].to_numpy(dtype=np.uint8).reshape(-1, 28, 28)
    source_idx = np.arange(len(df), dtype=np.int64)
    is_augmented = np.zeros(len(df), dtype=np.uint8)
    return images, labels, source_idx, is_augmented


def split_data(
    images: np.ndarray,
    labels: np.ndarray,
    source_idx: np.ndarray,
    val_size: float = 0.1,
    random_state: int = 42,
) -> Tuple[
    Tuple[np.ndarray, np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Stratified 90/10 train/val split before any augmentation."""
    idx_all = np.arange(len(labels))
    train_idx, val_idx = train_test_split(
        idx_all, test_size=val_size, stratify=labels, random_state=random_state
    )
    return (
        (images[train_idx], labels[train_idx], source_idx[train_idx]),
        (images[val_idx], labels[val_idx], source_idx[val_idx]),
    )


def compute_inverse_affine_params(
    rotation_deg: float,
    scale: float,
    shear_x: float,
    tx: float,
    ty: float,
    center: Tuple[float, float] = (13.5, 13.5),
) -> Tuple[float, float, float, float, float, float]:
    """Compute 6-tuple inverse affine parameters for PIL Image.transform."""
    cx, cy = center
    theta = np.deg2rad(rotation_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    t_to_orig = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
    h_mat = np.array([[1.0, float(shear_x), 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    s_mat = np.array([[float(scale), 0.0, 0.0], [0.0, float(scale), 0.0], [0.0, 0.0, 1.0]])
    r_mat = np.array([[cos_t, -sin_t, 0.0], [sin_t, cos_t, 0.0], [0.0, 0.0, 1.0]])
    t_from_orig = np.array([[1.0, 0.0, cx + float(tx)], [0.0, 1.0, cy + float(ty)], [0.0, 0.0, 1.0]])

    m_forward = t_from_orig @ r_mat @ s_mat @ h_mat @ t_to_orig
    m_inv = np.linalg.inv(m_forward)
    return tuple(float(x) for x in m_inv[:2, :].ravel())  # type: ignore[return-value]


def augment_training_data(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    train_source_idx: np.ndarray,
    copies: int = 2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `copies` label-preserving affine transforms per training image."""
    n_train = len(train_images)
    total_samples = n_train * (1 + copies)
    print(f"[Augment] Creating {total_samples:,} train images ({n_train:,} clean + {n_train*copies:,} augmented)...")
    t0 = time.time()

    rng = np.random.default_rng(seed)
    out_images = np.empty((total_samples, 28, 28), dtype=np.uint8)
    out_labels = np.empty(total_samples, dtype=np.int64)
    out_source_idx = np.empty(total_samples, dtype=np.int64)
    out_is_augmented = np.empty(total_samples, dtype=np.uint8)

    out_images[:n_train] = train_images
    out_labels[:n_train] = train_labels
    out_source_idx[:n_train] = train_source_idx
    out_is_augmented[:n_train] = 0

    if copies == 0:
        return out_images, out_labels, out_source_idx, out_is_augmented

    n_aug = n_train * copies
    rotations = rng.uniform(-10.0, 10.0, size=n_aug)
    scales = rng.uniform(0.90, 1.10, size=n_aug)
    shears = rng.uniform(-0.20, 0.20, size=n_aug)
    txs = rng.integers(-2, 3, size=n_aug)
    tys = rng.integers(-2, 3, size=n_aug)

    write_idx = n_train
    param_idx = 0
    for _ in range(copies):
        for i in range(n_train):
            affine_params = compute_inverse_affine_params(
                rotation_deg=rotations[param_idx],
                scale=scales[param_idx],
                shear_x=shears[param_idx],
                tx=txs[param_idx],
                ty=tys[param_idx],
            )
            param_idx += 1
            pil_img = Image.fromarray(train_images[i], mode="L")
            transformed_img = pil_img.transform(
                (28, 28), Image.AFFINE, affine_params, resample=Image.BILINEAR, fillcolor=0
            )
            out_images[write_idx] = np.asarray(transformed_img, dtype=np.uint8)
            out_labels[write_idx] = train_labels[i]
            out_source_idx[write_idx] = train_source_idx[i]
            out_is_augmented[write_idx] = 1
            write_idx += 1

    print(f"          Done in {time.time() - t0:.2f}s.")
    return out_images, out_labels, out_source_idx, out_is_augmented


def ensure_shared_raw_images(
    copies: int = 2,
    seed: int = 42,
    val_size: float = 0.1,
    force_rebuild: bool = False,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Build or load shared raw-image NPZ archives (train, val, test) in
    `data/features/raw_images/`. Avoids duplicating 162k raw images across FS7-FS10.
    """
    SHARED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    train_npz = SHARED_IMAGES_DIR / "images_train.npz"
    val_npz = SHARED_IMAGES_DIR / "images_val.npz"
    test_npz = SHARED_IMAGES_DIR / "images_test.npz"

    if not force_rebuild and train_npz.is_file() and val_npz.is_file() and test_npz.is_file():
        print(f"[Shared Images] Loading cached raw images from {SHARED_IMAGES_DIR}...")
        return {
            "train": dict(np.load(train_npz)),
            "val": dict(np.load(val_npz)),
            "test": dict(np.load(test_npz)),
        }

    raw_images, raw_labels, raw_src = load_raw_train_data()
    (tr_img_o, tr_lbl_o, tr_src_o), (val_img, val_lbl, val_src) = split_data(
        raw_images, raw_labels, raw_src, val_size=val_size, random_state=seed
    )
    val_is_aug = np.zeros(len(val_img), dtype=np.uint8)

    tr_img, tr_lbl, tr_src, tr_aug = augment_training_data(
        tr_img_o, tr_lbl_o, tr_src_o, copies=copies, seed=seed
    )
    te_img, te_lbl, te_src, te_aug = load_raw_test_data()

    print(f"[Shared Images] Saving raw NPZs to {SHARED_IMAGES_DIR}...")
    np.savez_compressed(train_npz, raw=tr_img, labels=tr_lbl, source_idx=tr_src, is_augmented=tr_aug)
    np.savez_compressed(val_npz, raw=val_img, labels=val_lbl, source_idx=val_src, is_augmented=val_is_aug)
    np.savez_compressed(test_npz, raw=te_img, labels=te_lbl, source_idx=te_src, is_augmented=te_aug)

    return {
        "train": {"raw": tr_img, "labels": tr_lbl, "source_idx": tr_src, "is_augmented": tr_aug},
        "val": {"raw": val_img, "labels": val_lbl, "source_idx": val_src, "is_augmented": val_is_aug},
        "test": {"raw": te_img, "labels": te_lbl, "source_idx": te_src, "is_augmented": te_aug},
    }


def normalize_and_save_feature_space(
    output_dir: Path,
    feature_names: List[str],
    train_feats: np.ndarray,
    val_feats: np.ndarray,
    test_feats: np.ndarray,
    splits: Dict[str, Dict[str, np.ndarray]],
    config: dict,
    readme_text: str,
) -> None:
    """Fit StandardScaler strictly on train, transform val/test, and save CSVs + metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Scale & Save] Fitting StandardScaler strictly on train ({train_feats.shape})...")
    scaler = StandardScaler()
    scaler.fit(train_feats)

    constant_cols = np.where(scaler.var_ == 0.0)[0]
    if len(constant_cols) > 0:
        print(f"               Zero-variance columns handled safely as 0.0: {[feature_names[i] for i in constant_cols]}")

    def _transform(x: np.ndarray) -> np.ndarray:
        return np.nan_to_num(scaler.transform(x), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    train_scaled = _transform(train_feats)
    val_scaled = _transform(val_feats)
    test_scaled = _transform(test_feats)

    def _save_csv(split_name: str, feats: np.ndarray, filename: str) -> None:
        s = splits[split_name]
        df = pd.DataFrame(feats, columns=feature_names)
        df.insert(0, "label", s["labels"])
        df["source_idx"] = s["source_idx"]
        df["is_augmented"] = s["is_augmented"]
        out_path = output_dir / filename
        df.to_csv(out_path, index=False)
        print(f"               Saved {filename}: {len(df):,} rows x {len(feature_names)} features")

    _save_csv("train", train_feats.astype(np.float32), "train.csv")
    _save_csv("val", val_feats.astype(np.float32), "val.csv")
    _save_csv("test", test_feats.astype(np.float32), "test.csv")
    _save_csv("train", train_scaled, "train_scaled.csv")
    _save_csv("val", val_scaled, "val_scaled.csv")
    _save_csv("test", test_scaled, "test_scaled.csv")

    joblib.dump(scaler, output_dir / "scaler.joblib")
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output_dir / "README.md").write_text(readme_text, encoding="utf-8")
    print(f"               Saved scaler.joblib, config.json, README.md in {output_dir}")
