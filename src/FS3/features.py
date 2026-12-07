"""Representation A3: concentric square ring means (14 features)."""
import numpy as np

N_RINGS = 14


def ring_index_map():
    """Ring id per pixel: 0 = outer border ... 13 = central 2x2 block."""
    r, c = np.indices((28, 28))
    return np.minimum.reduce([r, c, 27 - r, 27 - c])


def _mean_matrix():
    ids = ring_index_map().ravel()
    P = np.zeros((784, N_RINGS), dtype=np.float32)
    P[np.arange(784), ids] = 1.0
    sizes = P.sum(axis=0)
    return P, sizes


def ring_means(X):
    """X: (N,28,28) or (N,784) in [0,1] -> (N,14) mean pixel value per ring."""
    P, sizes = _mean_matrix()
    return (X.reshape(len(X), 784).astype(np.float32) @ P) / sizes


def ring_sums(X):
    """Ablation: plain sums instead of means."""
    P, _ = _mean_matrix()
    return X.reshape(len(X), 784).astype(np.float32) @ P
