"""Load MNIST CSVs, validate them, and make a stratified train/validation split."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


def load_csv(path):
    """Return (images uint8 (N,28,28), labels int64 (N,)). Layout: label, then 784 pixels."""
    with open(path) as f:
        first = f.readline().split(",")[0].strip().strip('"')
    has_header = not first.lstrip("-").isdigit()      # e.g. "label,1x1,1x2,..."
    df = pd.read_csv(path, header=0 if has_header else None)
    data = df.to_numpy()
    y = data[:, 0].astype(np.int64)
    X = data[:, 1:].astype(np.uint8).reshape(-1, 28, 28)
    return X, y


def validate(X, y, name):
    """Basic sanity checks; prints a short report."""
    assert X.shape[1:] == (28, 28), f"{name}: unexpected image shape {X.shape}"
    assert X.min() >= 0 and X.max() <= 255, f"{name}: pixels outside 0-255"
    assert set(np.unique(y)) <= set(range(10)), f"{name}: labels outside 0-9"
    counts = np.bincount(y, minlength=10)
    print(f"[{name}] images={X.shape}  pixel range=({X.min()}, {X.max()})")
    print(f"[{name}] class counts: {counts.tolist()}")


def stratified_split(X, y, val_size=6000, seed=SEED):
    """Stratified split of the ORIGINAL training set. Do this before any augmentation."""
    idx = np.arange(len(y))
    tr_idx, va_idx = train_test_split(idx, test_size=val_size, stratify=y, random_state=seed)
    return tr_idx, va_idx
