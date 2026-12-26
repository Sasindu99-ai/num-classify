"""FS1 (RAW 784) Final Test Evaluation & Visualization Stage.

Loads all 9 fitted classifiers saved during the validation phase and evaluates them
once on the strictly held-out 10,000-sample test set. Computes full metrics,
per-digit confusion pairs, and generates diagnostic figures.
"""

from pathlib import Path
import json
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scipy.special import softmax
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


OUTPUT = Path("results/FS1")


def _get_scores_for_auc(model: object, X_test: np.ndarray) -> np.ndarray:
    """Return strictly row-normalized float64 (N, 10) probabilities for OVR ROC-AUC."""
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(X_test), dtype=np.float64)
    elif hasattr(model, "decision_function"):
        df = np.asarray(model.decision_function(X_test), dtype=np.float64)
        if df.ndim == 2 and df.shape[1] == 10:
            probs = softmax(df, axis=1)
        else:
            raise RuntimeError(f"Model {type(model).__name__} returned unexpected decision_function shape {df.shape}.")
    else:
        raise RuntimeError(f"Model {type(model).__name__} provides neither predict_proba nor 10-class decision_function.")
    probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    probs = np.clip(probs, 0.0, None)
    row_sums = probs.sum(axis=1, keepdims=True)
    zero_rows = (row_sums[:, 0] <= 0.0)
    if np.any(zero_rows):
        probs[zero_rows] = 1.0 / probs.shape[1]
        row_sums = probs.sum(axis=1, keepdims=True)
    return probs / row_sums


def _most_confused_pair(cm: np.ndarray) -> tuple[str, int, int, int]:
    """Return (formatted string, true_digit, pred_digit, count) for largest off-diagonal error."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    idx = np.unravel_index(np.argmax(off), off.shape)
    t_d, p_d = int(idx[0]), int(idx[1])
    cnt = int(off[t_d, p_d])
    return f"{t_d}->{p_d} ({cnt})", t_d, p_d, cnt


def evaluate() -> None:
    tables_dir = OUTPUT / "tables"
    figures_dir = OUTPUT / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    data = np.load("data/features/FS1/raw784.npz")
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    val_df = pd.read_csv(tables_dir / "validation_results.csv")
    rows = []
    cms: dict[str, np.ndarray] = {}
    details: dict[str, dict] = {}

    for _, vrow in val_df.iterrows():
        name = str(vrow["Model"])
        model_path = Path(str(vrow["Model File"]))
        bundle = joblib.load(model_path)
        model = bundle["model"]
        settings = bundle.get("settings", vrow.get("Settings", ""))

        t0 = time.perf_counter()
        preds = model.predict(X_test)
        infer_elapsed = time.perf_counter() - t0

        scores = _get_scores_for_auc(model, X_test)
        cm = confusion_matrix(y_test, preds)
        cms[name] = cm
        pair_str, t_d, p_d, cnt = _most_confused_pair(cm)

        test_acc = accuracy_score(y_test, preds) * 100.0
        macro_f1 = f1_score(y_test, preds, average="macro")
        weighted_f1 = f1_score(y_test, preds, average="weighted")
        micro_f1 = f1_score(y_test, preds, average="micro")
        macro_prec = precision_score(y_test, preds, average="macro", zero_division=0)
        macro_rec = recall_score(y_test, preds, average="macro")
        roc_auc = roc_auc_score(y_test, scores, multi_class="ovr", average="macro")
        latency_ms_1k = infer_elapsed * 1000.0 * (1000.0 / len(X_test))
        model_size_mb = float(vrow["Model Size (MB)"])

        rows.append(
            {
                "Model": name,
                "Representation": "Raw Flattened Pixels (FS1 - 784D)",
                "Val Accuracy (%)": float(vrow["Val Accuracy (%)"]),
                "Test Accuracy (%)": float(test_acc),
                "Macro F1": float(macro_f1),
                "Weighted F1": float(weighted_f1),
                "Micro F1": float(micro_f1),
                "Macro Precision": float(macro_prec),
                "Macro Recall": float(macro_rec),
                "ROC-AUC (Macro OVR)": float(roc_auc),
                "Train Time (s)": float(vrow["Train Time (s)"]),
                "Inference Latency (ms/1k)": float(latency_ms_1k),
                "Model Size (MB)": model_size_mb,
            }
        )

        details[name] = {
            "settings": settings,
            "train_acc_pct": float(vrow["Train Accuracy (%)"]),
            "val_acc_pct": float(vrow["Val Accuracy (%)"]),
            "test_acc_pct": float(test_acc),
            "macro_f1": float(macro_f1),
            "macro_precision": float(macro_prec),
            "macro_recall": float(macro_rec),
            "roc_auc_ovr": float(roc_auc),
            "train_time_s": float(vrow["Train Time (s)"]),
            "infer_time_10k_s": float(infer_elapsed),
            "latency_ms_per_1k": float(latency_ms_1k),
            "model_size_mb": model_size_mb,
            "most_confused_pair": pair_str,
            "confused_true": t_d,
            "confused_pred": p_d,
            "confused_count": cnt,
        }
        print(
            f"[FS1 TEST] {name:30s} | Test={test_acc:6.2f}% | Macro F1={macro_f1:.4f} | "
            f"AUC={roc_auc:.4f} | Confused={pair_str}",
            flush=True,
        )

    summary_df = pd.DataFrame(rows).sort_values("Test Accuracy (%)", ascending=False).reset_index(drop=True)
    summary_df.to_csv(tables_dir / "classification_summary.csv", index=False)
    with open(tables_dir / "classification_details.json", "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)

    top3 = list(summary_df["Model"].head(3))
    best_name = top3[0]

    # Plot 1: Best classifier confusion matrix
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    sns.heatmap(cms[best_name], annot=True, fmt="d", cmap="Blues", ax=ax, cbar_kws={"label": "Count"})
    best_row = summary_df.iloc[0]
    ax.set_xlabel("Predicted Digit")
    ax.set_ylabel("True Digit")
    ax.set_title(
        f"FS1 (Raw 784D) — Best Classifier Confusion Matrix: {best_name}\n"
        f"Test Acc={best_row['Test Accuracy (%)']:.2f}%, Macro F1={best_row['Macro F1']:.4f}"
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix_best.png", dpi=200)
    plt.close(fig)

    # Plot 2: Top-3 classifiers side-by-side confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for ax, mname in zip(axes, top3):
        mrow = summary_df[summary_df["Model"] == mname].iloc[0]
        sns.heatmap(cms[mname], annot=True, fmt="d", cmap="Blues", cbar=False, annot_kws={"size": 7}, ax=ax)
        ax.set_title(f"{mname}\nAcc={mrow['Test Accuracy (%)']:.2f}% | F1={mrow['Macro F1']:.4f}", fontsize=9.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.suptitle("FS1 (Raw 784D) — Top 3 Classifiers Confusion Matrices (10,000 Test Samples)", y=1.02)
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrices_top3.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Validation vs Test accuracy bar chart
    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    x = np.arange(len(summary_df))
    w = 0.38
    b1 = ax.bar(x - w / 2, summary_df["Val Accuracy (%)"], w, label="Validation (6k)", color="#64748B")
    b2 = ax.bar(x + w / 2, summary_df["Test Accuracy (%)"], w, label="Test (10k)", color="#1F3A5F")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["Model"], rotation=24, ha="right", fontsize=8.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("FS1 (Raw 784D) — Supervised Classifier Comparison (Validation vs. Held-Out Test)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=200)
    plt.close(fig)

    # Plot 4: 28x28 pixel mean & variance map (spatial distribution profile)
    mean_img = X_train.mean(axis=0).reshape(28, 28)
    std_img = X_train.std(axis=0).reshape(28, 28)
    dead_pixels = int((std_img < 1e-6).sum())
    low_var_pixels = int((std_img < 0.05).sum())

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4))
    im0 = axes[0].imshow(mean_img, cmap="inferno")
    axes[0].set_title("Mean Pixel Intensity (54k Clean Train)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(std_img, cmap="viridis")
    axes[1].set_title(f"Pixel Std. Dev.\n({dead_pixels} zero-var, {low_var_pixels} low-var <0.05 / 784)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.suptitle("FS1 (Raw 784D) — 28×28 Spatial Intensity & Variance Profile", y=1.01)
    fig.tight_layout()
    fig.savefig(figures_dir / "feature_variance_map.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"[FS1] Best test model: {best_name} ({best_row['Test Accuracy (%)']:.2f}%)", flush=True)


if __name__ == "__main__":
    evaluate()
