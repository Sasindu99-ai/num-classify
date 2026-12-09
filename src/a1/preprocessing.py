
import numpy as np
from src.common.data_loading import load_clean_partitions


def load_data():
    X_train, y_train, X_val, y_val, X_test, y_test = (
        load_clean_partitions()
    )

    return (
        X_train.astype(np.float32), y_train,
        X_val.astype(np.float32), y_val,
        X_test.astype(np.float32), y_test
    )


if __name__ == "__main__":
    data = load_data()

    print("Training:", data[0].shape)
    print("Validation:", data[2].shape)
    print("Testing:", data[4].shape)
