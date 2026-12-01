"""FS10 Sanity Checks: Non-Linear Autoencoder Components (24 ordered features)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import joblib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.common.raw_sanity import run_common_sanity_checks

DATA_DIR = PROJECT_ROOT / "data" / "features" / "fs10_nonlinear_ae24"


def _load_ae_module():
    spec = importlib.util.spec_from_file_location(
        "fs10_prep", PROJECT_ROOT / "src" / "FS10" / "0_preprocessing_pipeline.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def recompute_ae24(images: np.ndarray) -> np.ndarray:
    mod = _load_ae_module()
    model = mod.RawMNISTAutoencoder(latent_dim=24)
    model.load_state_dict(torch.load(DATA_DIR / "autoencoder.pt", map_location="cpu"))
    model.eval()
    latent_pca = joblib.load(DATA_DIR / "latent_pca.joblib")
    x = torch.from_numpy(images.reshape(-1, 784).astype(np.float32) / 255.0)
    with torch.no_grad():
        _, z = model(x)
    return latent_pca.transform(z.numpy()).astype(np.float32)


if __name__ == "__main__":
    run_common_sanity_checks("FS10", DATA_DIR, 24, recompute_ae24)
