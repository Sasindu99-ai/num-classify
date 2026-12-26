
import numpy as np
from pathlib import Path
from src.FS1.preprocessing import load_data


OUTPUT = Path("data/features/FS1")


def extract_features(images):
    return images.reshape(-1, 784).astype(np.float32)


def prepare_features():
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()

    X_train = extract_features(X_train)
    X_val = extract_features(X_val)
    X_test = extract_features(X_test)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT / "raw784.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test
    )

    print("RAW 784 features saved.")


if __name__ == "__main__":
    prepare_features()
