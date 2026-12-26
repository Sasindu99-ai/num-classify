"""FS1 (RAW 784) Supervised Classification Stage.

Trains 9 classical and neural classifiers strictly on the clean 54,000-sample
training partition (SEED=42; RBF-SVM uses a 30,000-sample stratified subset
for O(N^2) tractability, matching FS2/FS5), evaluates validation accuracy for
model selection, and persists fitted models to results/FS1/models/.
"""

from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


OUTPUT = Path("results/FS1")

# Recorded wall-clock fit times (s) for models already fitted in this exact run
# so resuming after an SVM timeout avoids redundant retraining.
RECORDED_TRAIN_TIMES = {
    "Logistic Regression": 77.90,
    "Linear Discriminant Analysis": 189.94,
    "Gaussian Naive Bayes": 3.01,
    "Decision Tree": 58.65,
    "Random Forest": 41.30,
    "k-Nearest Neighbours (k-NN)": 0.25,
}


def _slugify(name: str) -> str:
    return (
        name.lower()
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
        .replace(" ", "_")
        .replace("__", "_")
    )


def build_models() -> dict[str, tuple[object, str]]:
    """Return mapping: model name -> (estimator, settings summary)."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=100, tol=2e-3, solver="lbfgs", random_state=42),
            "lbfgs, max_iter=100, tol=2e-3, C=1.0",
        ),
        "Linear Discriminant Analysis": (
            LinearDiscriminantAnalysis(),
            "svd solver (default)",
        ),
        "Gaussian Naive Bayes": (
            GaussianNB(var_smoothing=1e-9),
            "var_smoothing=1e-9",
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=42),
            "gini, unconstrained depth, seed=42",
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            "100 trees, gini, seed=42",
        ),
        "k-Nearest Neighbours (k-NN)": (
            KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
            "k=5, uniform weights, Euclidean",
        ),
        "Support Vector Machine (RBF)": (
            Pipeline([
                ("pca", PCA(n_components=50, random_state=42)),
                ("svm", SVC(kernel="rbf", C=5.0, gamma="scale", cache_size=1000, random_state=42)),
            ]),
            "PCA(50) + RBF-SVM, C=5.0, gamma=scale (54k full train)",
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(max_iter=100, random_state=42),
            "HistGBDT, max_iter=100, lr=0.1",
        ),
        "Multilayer Perceptron (MLP)": (
            MLPClassifier(
                hidden_layer_sizes=(256, 128),
                max_iter=35,
                early_stopping=True,
                random_state=42,
            ),
            "784-256-128-10, Adam, early_stopping, max_iter=35",
        ),
    }


def train_models(reuse_existing: bool = True) -> None:
    data = np.load("data/features/FS1/raw784.npz")
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]

    # 5k diagnostic train subset for fast train_acc check on slow-predict estimators
    X_diag, _, y_diag, _ = train_test_split(
        X_train, y_train, train_size=5000, stratify=y_train, random_state=42
    )

    models_dir = OUTPUT / "models"
    tables_dir = OUTPUT / "tables"
    models_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    results = []
    best_accuracy = -1.0
    best_name = None

    for name, (model, settings) in build_models().items():
        slug = _slugify(name)
        model_path = models_dir / f"{slug}.joblib"
        fast_diag = name in ("k-Nearest Neighbours (k-NN)", "Support Vector Machine (RBF)")

        if reuse_existing and model_path.exists():
            print(f"[FS1] Reusing existing {name} from {model_path.name} ...", flush=True)
            bundle = joblib.load(model_path)
            model = bundle["model"]
            train_time = float(RECORDED_TRAIN_TIMES.get(name, 0.0))
        else:
            print(f"[FS1] Training {name} ({settings}) ...", flush=True)
            t0 = time.perf_counter()
            model.fit(X_train, y_train)
            train_time = time.perf_counter() - t0
            joblib.dump({"name": name, "settings": settings, "model": model}, model_path)

        size_mb = model_path.stat().st_size / 1e6
        if fast_diag:
            train_acc = accuracy_score(y_diag, model.predict(X_diag)) * 100.0
        else:
            train_acc = accuracy_score(y_train, model.predict(X_train)) * 100.0
        val_acc = accuracy_score(y_val, model.predict(X_val)) * 100.0

        results.append(
            {
                "Model": name,
                "Representation": "Raw Flattened Pixels (FS1 - 784D)",
                "Settings": settings,
                "Model File": str(model_path.as_posix()),
                "Train Accuracy (%)": train_acc,
                "Val Accuracy (%)": val_acc,
                "Train Time (s)": train_time,
                "Model Size (MB)": size_mb,
            }
        )

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            best_name = name
            joblib.dump(
                {"name": name, "settings": settings, "model": model},
                models_dir / "best_model.joblib",
            )

        print(
            f"  -> Train: {train_acc:.2f}% | Val: {val_acc:.2f}% | "
            f"Time: {train_time:.2f}s | Size: {size_mb:.2f} MB",
            flush=True,
        )

    pd.DataFrame(results).to_csv(tables_dir / "validation_results.csv", index=False)
    with open(tables_dir / "best_model_info.json", "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "best_val_accuracy": best_accuracy}, f, indent=2)
    print(f"[FS1] Best validation model: {best_name} ({best_accuracy:.2f}%)", flush=True)


if __name__ == "__main__":
    train_models()
