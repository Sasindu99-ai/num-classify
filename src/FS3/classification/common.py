"""Shared helpers for Part A (classification on A3 ring-mean features)."""
import time
from pathlib import Path
import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, roc_auc_score)

ROOT = Path(__file__).resolve().parents[2]
FEAT = ROOT / "data/features/A3_features.npz"


def load_a3():
    return dict(np.load(FEAT))


def scores_for_auc(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    return model.decision_function(X)


def evaluate(model, X, y, with_auc=True):
    """Return metric dict. Precision/recall/F1 are reported macro- AND weighted-averaged."""
    t = time.perf_counter(); pred = model.predict(X); t_inf = time.perf_counter() - t
    out = {"accuracy": accuracy_score(y, pred), "infer_time_s": t_inf,
           "infer_ms_per_1000": 1000 * t_inf / len(y) * 1000}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y, pred, average=avg, zero_division=0)
        out.update({f"precision_{avg}": p, f"recall_{avg}": r, f"f1_{avg}": f})
    if with_auc:
        try:
            out["roc_auc_ovr_macro"] = roc_auc_score(y, scores_for_auc(model, X),
                                                     multi_class="ovr", average="macro")
        except Exception:
            out["roc_auc_ovr_macro"] = np.nan
    return out, pred, confusion_matrix(y, pred, labels=range(10))



