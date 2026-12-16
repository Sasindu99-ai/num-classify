
import numpy as np
import pandas as pd
import joblib
import time

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score


OUTPUT = Path("results/a1")


def train_models():
    data = np.load("data/features/a1/raw784.npz")

    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=500
        ),
        "LDA": LinearDiscriminantAnalysis(),
        "Gaussian NB": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            n_jobs=-1
        ),
        "SVM": SVC(
            kernel="rbf",
            probability=True,
            random_state=42
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            random_state=42
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=100,
            random_state=42
        )
    }

    (OUTPUT / "models").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "tables").mkdir(parents=True, exist_ok=True)

    results = []
    best_accuracy = -1

    for name, model in models.items():
        print(f"Training {name}...")

        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - start

        predictions = model.predict(X_val)
        accuracy = accuracy_score(y_val, predictions)

        results.append({
            "Model": name,
            "Representation": "RAW 784",
            "Val Accuracy (%)": accuracy * 100,
            "Train Time (s)": train_time
        })

        if accuracy > best_accuracy:
            best_accuracy = accuracy

            joblib.dump(
                {"name": name, "model": model},
                OUTPUT / "models/best_model.joblib"
            )

        print(f"{name}: {accuracy:.4f}")

    pd.DataFrame(results).to_csv(
        OUTPUT / "tables/validation_results.csv",
        index=False
    )


if __name__ == "__main__":
    train_models()
