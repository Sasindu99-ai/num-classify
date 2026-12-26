
import numpy as np


def verify_features():
    data = np.load("data/features/FS1/raw784.npz")

    expected = {
        "train": 54000,
        "val": 6000,
        "test": 10000
    }

    for split, count in expected.items():
        X = data[f"X_{split}"]
        y = data[f"y_{split}"]

        assert X.shape == (count, 784)
        assert len(X) == len(y)
        assert np.isfinite(X).all()
        assert X.min() >= 0
        assert X.max() <= 1
        assert set(np.unique(y)) == set(range(10))

        print(f"{split}: PASSED | {X.shape}")

    print("All sanity checks passed.")


if __name__ == "__main__":
    verify_features()
