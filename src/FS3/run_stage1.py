"""Stage 1 pipeline for A3: load -> validate -> split -> scale -> augment -> ring means -> standardise."""
import argparse
from pathlib import Path
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from data_loading import load_csv, validate, stratified_split, SEED
from augmentation import augment_dataset, augment_one
from features import ring_means, ring_index_map, N_RINGS
from utils import set_seed, write_config

ROOT = Path(__file__).resolve().parents[1]


def main(raw_dir, out_dir, res_dir, val_size, n_copies, save_aug_images=True):
    set_seed(SEED)
    out_dir.mkdir(parents=True, exist_ok=True); res_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "docs").mkdir(exist_ok=True)

    # 1. load + validate (raw CSVs are never modified)
    Xtr_u8, ytr = load_csv(raw_dir / "mnist_train.csv")
    Xte_u8, yte = load_csv(raw_dir / "mnist_test.csv")
    validate(Xtr_u8, ytr, "train"); validate(Xte_u8, yte, "test")

    # 2. stratified split BEFORE augmentation
    tr_idx, va_idx = stratified_split(Xtr_u8, ytr, val_size, SEED)
    assert not set(tr_idx) & set(va_idx)
    print(f"split: train={len(tr_idx)}  val={len(va_idx)}")

    # 3. scale to [0,1], keep 28x28
    Xtr = Xtr_u8[tr_idx].astype(np.float32) / 255.0; y_tr = ytr[tr_idx]
    Xva = Xtr_u8[va_idx].astype(np.float32) / 255.0; y_va = ytr[va_idx]
    Xte = Xte_u8.astype(np.float32) / 255.0

    # 4. augment TRAIN only
    Xaug, yaug, src_idx, is_aug = augment_dataset(Xtr, y_tr, n_copies=n_copies, seed=SEED)
    print(f"augmented train: {Xaug.shape} (originals + {n_copies} copies each)")

    # 5. ring means (same fixed function for every split)
    F_aug, F_va, F_te = ring_means(Xaug), ring_means(Xva), ring_means(Xte)
    F_tr_clean = F_aug[~is_aug]
    assert F_aug.shape[1] == N_RINGS
    print("mean ring value (train, originals):", np.round(F_tr_clean.mean(0), 4).tolist())

    # 6. standardise: fit on training features only
    scaler = StandardScaler().fit(F_aug)
    S_aug, S_va, S_te = (scaler.transform(F) for F in (F_aug, F_va, F_te))

    # save everything
    np.savez_compressed(out_dir / "A3_features.npz",
        F_train_aug=F_aug, y_train_aug=yaug, src_idx=src_idx, is_aug=is_aug,
        F_val=F_va, y_val=y_va, F_test=F_te, y_test=yte,
        S_train_aug=S_aug, S_val=S_va, S_test=S_te, train_idx=tr_idx, val_idx=va_idx)
    if save_aug_images:   # ~500 MB; for the optional CNN reference / augmentation ablation
        np.save(out_dir / "train_aug_images.npy", Xaug)
    # clean (un-augmented) images as uint8 .npy; divide by 255 after loading
    np.save(out_dir / "X_train.npy", Xtr_u8[tr_idx]); np.save(out_dir / "y_train.npy", y_tr)
    np.save(out_dir / "X_val.npy", Xtr_u8[va_idx]);   np.save(out_dir / "y_val.npy", y_va)
    np.save(out_dir / "X_test.npy", Xte_u8);          np.save(out_dir / "y_test.npy", yte)
    write_config(out_dir / "config.json", {
        "seed": SEED, "val_size": val_size, "n_copies": n_copies,
        "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "n_test": int(len(yte)),
        "n_train_augmented_total": int(len(yaug)),
        "augmentation": {"rotation_deg": 10, "shear": 0.2, "scale": [0.9, 1.1], "shift_px": 2,
                         "elastic_prob": 0.3, "elastic_alpha": 8.0, "elastic_sigma": 4.0},
        "features": "A3: mean pixel value of 14 concentric square rings, ring = min(r,c,27-r,27-c)",
        "scaler": "StandardScaler fitted on augmented training features only"})
    joblib.dump(scaler, out_dir / "A3_scaler.joblib")

    # sanity figures
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].imshow(ring_index_map(), cmap="viridis"); ax[0].set_title("Ring index map")
    ax[1].bar(range(N_RINGS), F_tr_clean.mean(0)); ax[1].set_xlabel("ring"); ax[1].set_title("Mean ring value (train)")
    fig.tight_layout(); fig.savefig(res_dir / "stage1_rings.png", dpi=150); plt.close(fig)

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(2, 8, figsize=(12, 3.2))
    for j in range(8):
        ax[0, j].imshow(Xtr[j], cmap="gray"); ax[1, j].imshow(augment_one(Xtr[j], rng), cmap="gray")
        ax[0, j].axis("off"); ax[1, j].axis("off")
    ax[0, 0].set_title("original", loc="left"); ax[1, 0].set_title("augmented", loc="left")
    fig.tight_layout(); fig.savefig(res_dir / "stage1_augmentation.png", dpi=150); plt.close(fig)
    print("saved to", out_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data/features")
    p.add_argument("--res-dir", type=Path, default=ROOT / "results")
    p.add_argument("--val-size", type=int, default=6000)
    p.add_argument("--copies", type=int, default=2)
    p.add_argument("--skip-aug-images", action="store_true", help="do not save the 500 MB augmented image file")
    a = p.parse_args()
    main(a.raw_dir, a.out_dir, a.res_dir, a.val_size, a.copies, not a.skip_aug_images)
