"""Part A on A3: tune on the VALIDATION set, then evaluate the chosen models ONCE on the test set."""
import argparse, itertools, time, json
from pathlib import Path
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from common import load_a3, evaluate, ROOT

SEED = 42
# name -> (class, fixed kwargs, grid, uses standardised features, max training rows for the FINAL fit)
MODELS = {
 "LogReg":       (LogisticRegression, dict(max_iter=500), {"C": [0.1, 1, 10]}, True, None),
 "kNN":          (KNeighborsClassifier, dict(n_jobs=-1), {"n_neighbors": [3, 5, 11, 21]}, True, None),
 "SVM-RBF":      (SVC, dict(kernel="rbf", probability=False), {"C": [1, 10], "gamma": ["scale", 0.1]}, True, 40000),
 "DecisionTree": (DecisionTreeClassifier, dict(random_state=SEED), {"max_depth": [8, 12, 20, None]}, False, None),
 "RandomForest": (RandomForestClassifier, dict(n_jobs=-1, random_state=SEED),
                  {"n_estimators": [100, 300], "max_depth": [None, 20]}, False, None),
 "HistGradBoost":(HistGradientBoostingClassifier, dict(random_state=SEED),
                  {"max_iter": [100, 300], "learning_rate": [0.05, 0.1]}, False, None),
 "NaiveBayes":   (GaussianNB, {}, {"var_smoothing": [1e-9, 1e-7, 1e-5]}, True, None),
 "LDA":          (LinearDiscriminantAnalysis, {}, {"solver": ["svd", "lsqr"]}, True, None),
 "MLP":          (MLPClassifier, dict(early_stopping=True, max_iter=200, random_state=SEED),
                  {"hidden_layer_sizes": [(64,), (128, 64)], "alpha": [1e-4, 1e-2]}, True, None),
}


def grid(d):
    keys = list(d); return [dict(zip(keys, v)) for v in itertools.product(*d.values())]


def save_merged(path, new, names, sort=None):
    """Write results; keep rows of models not re-run this time, so models can be run in several batches."""
    if path.exists():
        old = pd.read_csv(path); new = pd.concat([old[~old["model"].isin(new["model"].unique())], new])
    if sort: new = new.sort_values(sort, ascending=False)
    new.to_csv(path, index=False)


def main(tune_rows, only):
    D = load_a3(); res = ROOT / "results"; res.mkdir(exist_ok=True)
    ytr, yva, yte = D["y_train_aug"], D["y_val"], D["y_test"]
    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(ytr), size=min(tune_rows, len(ytr)), replace=False)   # tuning subset (train rows only)
    tune_log, final_rows, cms = [], [], {}
    names = only or list(MODELS)

    for name in names:
        cls, fixed, g, scaled, cap = MODELS[name]
        Xtr, Xva, Xte = (D["S_train_aug"], D["S_val"], D["S_test"]) if scaled else (D["F_train_aug"], D["F_val"], D["F_test"])
        # ---- 1) tune on validation set (test set not touched) ----
        best, best_acc = None, -1
        for params in grid(g):
            m = cls(**fixed, **params); t = time.perf_counter(); m.fit(Xtr[sub], ytr[sub])
            acc = float((m.predict(Xva) == yva).mean())
            tune_log.append({"model": name, **{k: str(v) for k, v in params.items()},
                             "val_acc": acc, "fit_s": time.perf_counter() - t, "tune_rows": len(sub)})
            if acc > best_acc: best, best_acc = params, acc
        print(f"[{name}] best on validation: {best}  val_acc={best_acc:.4f}", flush=True)
        # ---- 2) refit best setting on the training set ----
        idx = np.arange(len(ytr))
        if cap and cap < len(ytr): idx = rng.choice(len(ytr), size=cap, replace=False)
        model = cls(**fixed, **best); t = time.perf_counter(); model.fit(Xtr[idx], ytr[idx]); t_fit = time.perf_counter() - t
        # ---- 3) ONE evaluation on validation and on test ----
        mv, _, _ = evaluate(model, Xva, yva, with_auc=False)
        mt, pred, cm = evaluate(model, Xte, yte)
        final_rows.append({"model": name, "best_params": json.dumps({k: str(v) for k, v in best.items()}),
                           "train_rows": len(idx), "train_time_s": t_fit, "val_accuracy": mv["accuracy"],
                           **{f"test_{k}": v for k, v in mt.items()}})
        cms[name] = cm; np.save(res / f"cm_{name}.npy", cm)
        if name != "kNN":                      # kNN model file is huge (stores all training data)
            joblib.dump(model, res / f"model_{name}.joblib", compress=3)
        print(f"[{name}] TEST acc={mt['accuracy']:.4f} macroF1={mt['f1_macro']:.4f} fit={t_fit:.1f}s", flush=True)
        save_merged(res / "classification_tuning_log.csv", pd.DataFrame(tune_log), names)
        save_merged(res / "classification_results_A3.csv", pd.DataFrame(final_rows), names, sort="val_accuracy")

    # confusion matrix of best model + most confused pairs
    df = pd.read_csv(res / "classification_results_A3.csv"); top = df.iloc[0]["model"]; cm = cms.get(top, np.load(res / f"cm_{top}.npy"))
    fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(cm, cmap="Blues"); plt.colorbar(im)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.set_title(f"A3 test confusion matrix: {top}")
    for i in range(10):
        for j in range(10): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cm[i, j] > cm.max()/2 else "black")
    fig.tight_layout(); fig.savefig(res / "confusion_best_A3.png", dpi=150)
    off = [(cm[i, j] + cm[j, i], i, j) for i in range(10) for j in range(i + 1, 10)]
    print("most confused digit pairs (count both directions):", [(i, j, int(c)) for c, i, j in sorted(off, reverse=True)[:5]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tune-rows", type=int, default=30000)
    p.add_argument("--only", nargs="*", default=None, help="e.g. --only LDA LogReg")
    a = p.parse_args(); main(a.tune_rows, a.only)
