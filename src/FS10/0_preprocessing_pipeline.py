"""
Feature Space 10 (FS10) Preprocessing Pipeline:
Raw grayscale images (784 pixels) -> 24 Ordered Non-Linear Autoencoder Components.

Trains a symmetric PyTorch Deep Autoencoder (784 -> 512 -> 128 -> 24 -> 128 -> 512 -> 784)
strictly on the clean 54,000 training images, then applies an orthogonal PCA rotation
on the 24-dim latent space (fitted on clean train) so components `comp_00`..`comp_23`
are ordered by descending latent variance. Downstream models can select optimal k <= 24.

Execution from project root:
    python src/FS10/0_preprocessing_pipeline.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.raw_pipeline import ensure_shared_raw_images, normalize_and_save_feature_space

OUTPUT_DIR = PROJECT_ROOT / "data" / "features" / "fs10_nonlinear_ae24"
LATENT_DIM = 24


class RawMNISTAutoencoder(nn.Module):
    """Deep symmetric non-linear autoencoder for 28x28 raw MNIST images."""

    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(784, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Linear(512, 784),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


def train_autoencoder(
    train_clean_raw: np.ndarray,
    val_raw: np.ndarray,
    epochs: int = 35,
    batch_size: int = 256,
    seed: int = 42,
) -> Tuple[RawMNISTAutoencoder, float, float]:
    """Train autoencoder strictly on clean 54k training images; monitor val MSE."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Autoencoder] Training on {device} for {epochs} epochs (latent_dim={LATENT_DIM})...")

    x_tr = torch.from_numpy(train_clean_raw.reshape(-1, 784).astype(np.float32) / 255.0)
    x_va = torch.from_numpy(val_raw.reshape(-1, 784).astype(np.float32) / 255.0)

    tr_loader = DataLoader(TensorDataset(x_tr), batch_size=batch_size, shuffle=True, drop_last=False)
    model = RawMNISTAutoencoder(latent_dim=LATENT_DIM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    best_val_mse = float("inf")
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for (bx,) in tr_loader:
            bx = bx.to(device)
            optimizer.zero_grad()
            recon, _ = model(bx)
            loss = criterion(recon, bx)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(bx)
        scheduler.step()
        tr_loss /= len(x_tr)

        model.eval()
        with torch.no_grad():
            vx = x_va.to(device)
            vrecon, _ = model(vx)
            val_loss = criterion(vrecon, vx).item()

        if val_loss < best_val_mse:
            best_val_mse = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"              Epoch {epoch:02d}/{epochs} | Train MSE: {tr_loss:.5f} | Val MSE: {val_loss:.5f}")

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    print(f"              Autoencoder finished in {time.time() - t0:.2f}s (Best Val MSE: {best_val_mse:.5f}).")
    return model, tr_loss, best_val_mse


@torch.no_grad()
def encode_images(model: RawMNISTAutoencoder, raw_images: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Encode (N, 28, 28) uint8 images into (N, LATENT_DIM) float32 latent vectors."""
    device = next(model.parameters()).device
    x = torch.from_numpy(raw_images.reshape(-1, 784).astype(np.float32) / 255.0)
    out = []
    for i in range(0, len(x), batch_size):
        bx = x[i : i + batch_size].to(device)
        _, z = model(bx)
        out.append(z.cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def main() -> None:
    print("=" * 72)
    print("FS10 PREPROCESSING: RAW IMAGES (784) -> 24 NON-LINEAR AUTOENCODER COMPONENTS")
    print("=" * 72)
    splits = ensure_shared_raw_images(copies=2, seed=42, val_size=0.1)

    clean_mask = splits["train"]["is_augmented"] == 0
    clean_train_raw = splits["train"]["raw"][clean_mask]

    model, final_tr_mse, best_val_mse = train_autoencoder(clean_train_raw, splits["val"]["raw"])

    # Extract raw 24D latent codes
    z_train_clean = encode_images(model, clean_train_raw)
    z_train_all = encode_images(model, splits["train"]["raw"])
    z_val = encode_images(model, splits["val"]["raw"])
    z_test = encode_images(model, splits["test"]["raw"])

    # Orthogonal PCA rotation on 24D latent space (fitted strictly on clean train)
    # Preserves all 24 dims, ordering comp_00..comp_23 by descending latent variance
    latent_pca = PCA(n_components=LATENT_DIM, random_state=42)
    latent_pca.fit(z_train_clean)

    train_feats = latent_pca.transform(z_train_all).astype(np.float32)
    val_feats = latent_pca.transform(z_val).astype(np.float32)
    test_feats = latent_pca.transform(z_test).astype(np.float32)

    feature_names = [f"comp_{k:02d}" for k in range(LATENT_DIM)]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUTPUT_DIR / "autoencoder.pt")
    joblib.dump(latent_pca, OUTPUT_DIR / "latent_pca.joblib")

    config = {
        "feature_space": "FS10",
        "description": "Raw grayscale images (784) -> 24 ordered non-linear Autoencoder components",
        "num_features": LATENT_DIM,
        "feature_names": feature_names,
        "architecture": "784 -> 512 -> 128 -> 24 -> 128 -> 512 -> 784 (BatchNorm + GELU + Sigmoid)",
        "final_train_mse": float(final_tr_mse),
        "best_val_mse": float(best_val_mse),
        "latent_explained_variance_ratio": [float(v) for v in latent_pca.explained_variance_ratio_],
        "seed": 42,
        "copies": 2,
        "train_rows": len(train_feats),
        "val_rows": len(val_feats),
        "test_rows": len(test_feats),
    }
    readme = (
        "# FS10: Non-Linear Autoencoder Components (24 Ordered Components)\n\n"
        "- Trained symmetric PyTorch Autoencoder (`784 -> 512 -> 128 -> 24 -> 128 -> 512 -> 784`) strictly on 54,000 clean training images.\n"
        "- Applied orthogonal PCA rotation on the 24-dim latent space (fitted on clean train) so `comp_00..comp_23` are ordered by descending latent variance.\n"
        "- Downstream models can sweep `k <= 24` components to select the optimal dimensionality.\n"
    )
    normalize_and_save_feature_space(
        OUTPUT_DIR, feature_names, train_feats, val_feats, test_feats, splits, config, readme
    )


if __name__ == "__main__":
    main()
