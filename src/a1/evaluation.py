
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import time

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    ConfusionMatrixDisplay
)


def evaluate():
    output = Path("results/a1")
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    data = np.load("data/features/a1/raw784.npz")

    X_test = data["X_test"]
    y_test = data["y_test"]

    model_path = output / "models/best_model.joblib"
    saved = joblib.load(model_path)

    model = saved["model"]
    name = saved["name"]

    start = time.perf_counter()
    predictions = model.predict(X_test)
    elapsed = time.perf_counter() - start

    probabilities = model.predict_proba(X_test)

    summary = pd.read_csv(
        output / "tables/validation_results.csv"
    )

    metrics = {
        "Test Accuracy (%)":
            accuracy_score(y_test, predictions) * 100,
        "Macro F1":
            f1_score(y_test, predictions, average="macro"),
        "Weighted F1":
            f1_score(y_test, predictions, average="weighted"),
        "Micro F1":
            f1_score(y_test, predictions, average="micro"),
        "Macro Precision":
            precision_score(
                y_test, predictions,
                average="macro", zero_division=0
            ),
        "Macro Recall":
            recall_score(
                y_test, predictions, average="macro"
            ),
        "ROC-AUC (Macro OVR)":
            roc_auc_score(
                y_test, probabilities,
                multi_class="ovr", average="macro"
            ),
        "Inference Latency (ms/1k)":
            elapsed * 1000000 / len(X_test),
        "Model Size (MB)":
            model_path.stat().st_size / 1e6
    }

    for key, value in metrics.items():
        summary.loc[summary["Model"] == name, key] = value

    columns = [
        "Model", "Representation",
        "Val Accuracy (%)", "Test Accuracy (%)",
        "Macro F1", "Weighted F1", "Micro F1",
        "Macro Precision", "Macro Recall",
        "ROC-AUC (Macro OVR)", "Train Time (s)",
        "Inference Latency (ms/1k)", "Model Size (MB)"
    ]

    summary[columns].to_csv(
        output / "tables/classification_summary.csv",
        index=False
    )

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, cmap="Blues"
    )

    plt.title(f"RAW 784 - {name}")
    plt.tight_layout()
    plt.savefig(
        figures / "confusion_matrix.png", dpi=300
    )
    plt.close()

    summary.plot.bar(
        x="Model",
        y="Val Accuracy (%)",
        legend=False
    )

    plt.ylabel("Validation Accuracy (%)")
    plt.tight_layout()
    plt.savefig(
        figures / "model_comparison.png", dpi=300
    )
    plt.close()

    print("Best model:", name)
    print(metrics)


if __name__ == "__main__":
    evaluate()
