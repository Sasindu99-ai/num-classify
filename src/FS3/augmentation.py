"""Label-preserving augmentations for digits (training data only).

Rotation +-10 deg, shear +-0.2, scale 0.9-1.1, shift +-2 px, optional mild elastic.
"""
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter, map_coordinates

CENTRE = np.array([13.5, 13.5])  # centre of a 28x28 grid, (row, col)


def _affine(img, rng, max_rot=10, max_shear=0.2, scale=(0.9, 1.1), max_shift=2):
    th = np.deg2rad(rng.uniform(-max_rot, max_rot))
    sh = rng.uniform(-max_shear, max_shear)
    sc = rng.uniform(*scale)
    t = rng.uniform(-max_shift, max_shift, size=2)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    S = np.array([[1.0, 0.0], [sh, 1.0]])          # col += sh * row  (slant)
    A = sc * R @ S                                    # forward map: input -> output
    Ainv = np.linalg.inv(A)
    offset = CENTRE - Ainv @ (CENTRE + t)             # scipy wants output -> input
    return affine_transform(img, Ainv, offset=offset, order=1, mode="constant", cval=0.0)


def _elastic(img, rng, alpha=8.0, sigma=4.0):
    dr = gaussian_filter(rng.uniform(-1, 1, img.shape), sigma) * alpha
    dc = gaussian_filter(rng.uniform(-1, 1, img.shape), sigma) * alpha
    r, c = np.meshgrid(np.arange(28), np.arange(28), indexing="ij")
    return map_coordinates(img, [r + dr, c + dc], order=1, mode="constant", cval=0.0)


def augment_one(img, rng, elastic_prob=0.3):
    out = _affine(img, rng)
    if rng.random() < elastic_prob:
        out = _elastic(out, rng)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def augment_dataset(X, y, n_copies=2, seed=42, elastic_prob=0.3):
    """X: float images in [0,1], shape (N,28,28).

    Returns originals + n_copies augmented versions of each, plus:
      src_idx : index of the original image each row came from (use for grouped CV)
      is_aug  : False for originals, True for augmented copies
    """
    rng = np.random.default_rng(seed)
    N = len(X)
    Xo = np.empty((N * (1 + n_copies), 28, 28), dtype=np.float32)
    Xo[:N] = X
    for k in range(n_copies):
        for i in range(N):
            Xo[N * (k + 1) + i] = augment_one(X[i], rng, elastic_prob)
    yo = np.tile(y, 1 + n_copies)
    src_idx = np.tile(np.arange(N), 1 + n_copies)
    is_aug = np.r_[np.zeros(N, bool), np.ones(N * n_copies, bool)]
    return Xo, yo, src_idx, is_aug
