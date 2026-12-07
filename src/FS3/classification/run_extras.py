"""Part A extras on A3: per-digit metrics, misclassified examples, learning curve,
repeated seeds, and the three A3 ablations.

Uses the best settings found by run_classification.py (read from results/classification_results_A3.csv).
Hyper-parameters are NOT re-tuned here. Ablations are scored on the VALIDATION set only.
"""
import argparse, ast, json, time
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from common import load_a3, ROOT
from run_classification import MODELS

SEED = 42
RES = ROOT / "results"
RING_SIZES = np.array([108 - 8 * k for k in range(14)], dtype=np.float32)
DEFAULTS = {"MLP": {"hidden_layer_sizes": (128, 64), "alpha": 1e-4},
            "RandomForest": {"n_estimators": 300, "max_depth": None},
            "HistGradBoost": {"max_iter": 300, "learning_rate": 0.05},
            "kNN": {"n_neighbors": 21}, "DecisionTree": {"max_depth": 12}}
QUICK = {"n_estimators": 30, "max_iter": 30}      # shrinks models in --quick mode


def parse_params(s):
    out = {}
    for k, v in json.loads(s).items():
        try: out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError): out[k] = v
    return out


class Ctx:
    def __init__(self, quick, test_csv):
        self.D = load_a3(); self.quick = quick
        self.csv = pd.read_csv(RES / "classification_results_A3.csv") if (RES / "classification_results_A3.csv").exists() else None
        rng = np.random.default_rng(SEED)
        n = len(self.D["y_train_aug"])
        self.idx = rng.choice(n, 15000, replace=False) if quick else np.arange(n)   # training rows used
        self.test_csv = test_csv; self._cache = {}

    def params(self, name):
        p = dict(DEFAULTS.get(name, {}))
        if self.csv is not None and name in set(self.csv["model"]):
            p = parse_params(self.csv.loc[self.csv["model"] == name, "best_params"].iloc[0])
        if self.quick: p = {k: (QUICK[k] if k in QUICK else v) for k, v in p.items()}
        return p

    def arrays(self, name, scaled=None):
        D = self.D; sc = MODELS[name][3] if scaled is None else scaled
        return ((D["S_train_aug"], D["S_val"], D["S_test"]) if sc else (D["F_train_aug"], D["F_val"], D["F_test"]))

    def build(self, name, seed=None, **over):
        cls, fixed, _, _, _ = MODELS[name]; fixed = dict(fixed)
        if seed is not None and "random_state" in fixed: fixed["random_state"] = seed
        return cls(**fixed, **{**self.params(name), **over})

    def model(self, name):
        """Saved model from run_classification if available, otherwise refit with the best settings."""
        if name in self._cache: return self._cache[name]
        f = RES / f"model_{name}.joblib"
        if f.exists() and not self.quick: m = joblib.load(f)
        else:
            Xtr, _, _ = self.arrays(name); cap = MODELS[name][4]
            idx = self.idx if not cap else self.idx[: min(cap, len(self.idx))]
            m = self.build(name).fit(Xtr[idx], self.D["y_train_aug"][idx])
        self._cache[name] = m; return m

    def test_images(self):
        for f in (ROOT / "data/features/X_test.npy",):
            if f.exists(): return np.load(f)
        for f in ([self.test_csv] if self.test_csv else []) + [ROOT / "data/raw/mnist_test.csv"]:
            if f and f.exists():
                df = pd.read_csv(f); return df.iloc[:, 1:].to_numpy(np.uint8).reshape(-1, 28, 28)
        return None


def top_models(ctx, k=3):
    if ctx.csv is None: return ["MLP", "RandomForest", "HistGradBoost"][:k]
    return ctx.csv.sort_values("val_accuracy", ascending=False)["model"].tolist()[:k]


# ---------------------------------------------------------------- 1. per-digit metrics
def per_digit(ctx):
    yte = ctx.D["y_test"]; rows, preds = [], {}
    for name in top_models(ctx):
        _, _, Xte = ctx.arrays(name); p = ctx.model(name).predict(Xte); preds[name] = p
        rep = classification_report(yte, p, output_dict=True, zero_division=0)
        for d in range(10):
            r = rep[str(d)]; rows.append({"model": name, "digit": d, "precision": r["precision"],
                                          "recall": r["recall"], "f1": r["f1-score"], "support": int(r["support"])})
    df = pd.DataFrame(rows); df.to_csv(RES / "per_digit_metrics_A3.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 3.5)); w = 0.8 / len(preds)
    for i, (name, g) in enumerate(df.groupby("model", sort=False)):
        ax.bar(g["digit"] + i * w - 0.4 + w / 2, g["f1"], w, label=name)
    ax.set_xticks(range(10)); ax.set_xlabel("digit"); ax.set_ylabel("F1 (test)"); ax.legend(); ax.set_title("Per-digit F1, A3 features")
    fig.tight_layout(); fig.savefig(RES / "per_digit_f1_A3.png", dpi=150); plt.close(fig)
    print(df.pivot(index="digit", columns="model", values="f1").round(3).to_string())
    return preds


# ---------------------------------------------------------------- 2. misclassified examples
def error_examples(ctx, preds, n_pairs=4, n_show=8):
    X = ctx.test_images()
    if X is None: print("Skipped: no test images found (pass --test-csv path/to/mnist_test.csv)"); return
    best = top_models(ctx, 1)[0]; yte = ctx.D["y_test"]
    p = preds.get(best, ctx.model(best).predict(ctx.arrays(best)[2]))
    cm = confusion_matrix(yte, p, labels=range(10))
    pairs = sorted(((cm[i, j] + cm[j, i], i, j) for i in range(10) for j in range(i + 1, 10)), reverse=True)[:n_pairs]
    fig, ax = plt.subplots(2 * n_pairs, n_show, figsize=(1.2 * n_show, 2.5 * n_pairs))
    rng = np.random.default_rng(0)
    for r, (c, a, b) in enumerate(pairs):
        for k, (t, q) in enumerate(((a, b), (b, a))):
            idx = np.where((yte == t) & (p == q))[0]; idx = rng.permutation(idx)[:n_show]
            for j in range(n_show):
                axx = ax[2 * r + k, j]; axx.axis("off")
                if j < len(idx): axx.imshow(X[idx[j]], cmap="gray")
            ax[2 * r + k, 0].set_title(f"true {t} -> predicted {q}  ({cm[t, q]} errors)", loc="left", fontsize=8)
    fig.suptitle(f"Most confused pairs, {best} on A3 test set", y=1.0); fig.tight_layout()
    fig.savefig(RES / "misclassified_examples_A3.png", dpi=130); plt.close(fig)
    pd.DataFrame([{"digit_a": a, "digit_b": b, "errors_both_directions": int(c)} for c, a, b in pairs]).to_csv(RES / "confused_pairs_A3.csv", index=False)
    print("top confused pairs:", [(a, b, int(c)) for c, a, b in pairs])


# ---------------------------------------------------------------- 3. learning curve
def learning_curve(ctx, name="HistGradBoost", fixed_iters=False):
    over = {"early_stopping": False} if fixed_iters else {}
    tag = "_fixed_iters" if fixed_iters else ""
    Xtr, Xva, _ = ctx.arrays(name); y, yva = ctx.D["y_train_aug"], ctx.D["y_val"]
    sizes = [500, 1000, 2500, 5000, 10000, 20000, 50000, 162000]; sizes = [s for s in sizes if s <= len(ctx.idx)]
    rng = np.random.default_rng(SEED); rows = []
    for s in sizes:
        idx = rng.choice(ctx.idx, s, replace=False); m = ctx.build(name, **over).fit(Xtr[idx], y[idx])
        tr = rng.choice(idx, min(s, 5000), replace=False)
        rows.append({"model": name, "train_rows": s, "train_acc": float((m.predict(Xtr[tr]) == y[tr]).mean()),
                     "val_acc": float((m.predict(Xva) == yva).mean())}); print(rows[-1], flush=True)
    df = pd.DataFrame(rows); df.to_csv(RES / f"learning_curve_A3{tag}.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.5, 3.8)); ax.plot(df.train_rows, df.train_acc, "o-", label="train"); ax.plot(df.train_rows, df.val_acc, "o-", label="validation")
    ax.set_xscale("log"); ax.set_xlabel("training rows"); ax.set_ylabel("accuracy"); ax.set_title(f"Learning curve: {name}, A3" + (" (fixed iterations)" if fixed_iters else "")); ax.legend()
    fig.tight_layout(); fig.savefig(RES / f"learning_curve_A3{tag}.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- 4. repeated seeds
def repeated_seeds(ctx, names, n_seeds):
    y, yva, yte = ctx.D["y_train_aug"], ctx.D["y_val"], ctx.D["y_test"]; rows = []
    for name in names:
        Xtr, Xva, Xte = ctx.arrays(name)
        for s in range(n_seeds):
            t = time.perf_counter(); m = ctx.build(name, seed=SEED + s).fit(Xtr[ctx.idx], y[ctx.idx])
            rows.append({"model": name, "seed": SEED + s, "val_acc": float((m.predict(Xva) == yva).mean()),
                         "test_acc": float((m.predict(Xte) == yte).mean()), "fit_s": time.perf_counter() - t})
            print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(RES / "repeated_seeds_raw_A3.csv", index=False)
    raw = pd.DataFrame(rows)
    summ = raw.groupby("model").agg(runs=("seed", "count"), test_mean=("test_acc", "mean"), test_std=("test_acc", "std"),
                                    val_mean=("val_acc", "mean"), val_std=("val_acc", "std")).reset_index()
    summ.to_csv(RES / "repeated_seeds_summary_A3.csv", index=False); print(summ.round(4).to_string(index=False))


# ---------------------------------------------------------------- 5. ablations (validation set only)
def ablations(ctx, parts=("aug", "sums", "rings")):
    D = ctx.D; y, yva = D["y_train_aug"], D["y_val"]
    f = RES / "ablations_A3.csv"; rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    def add(exp, variant, model_name, Xtr, Xva, idx):
        m = ctx.build(model_name).fit(Xtr[idx], y[idx])
        new = {"experiment": exp, "variant": variant, "model": model_name, "n_features": Xtr.shape[1], "train_rows": len(idx),
               "val_acc": float((m.predict(Xva) == yva).mean())}; print(new, flush=True)
        rows[:] = [r for r in rows if (r["experiment"], r["variant"], r["model"]) != (exp, variant, model_name)] + [new]
        pd.DataFrame(rows).to_csv(f, index=False)          # saved after every result, so a crash loses nothing
    orig = np.intersect1d(np.where(~D["is_aug"])[0], ctx.idx) if ctx.quick else np.where(~D["is_aug"])[0]
    # A) with vs without augmentation
    for name in (("HistGradBoost", "kNN") if "aug" in parts else ()):
        Xtr, Xva, _ = ctx.arrays(name)
        add("augmentation", "no augmentation (originals only)", name, Xtr, Xva, orig)
        add("augmentation", "with augmentation (originals + 2 copies)", name, Xtr, Xva, ctx.idx)
    # B) ring means vs ring sums (sum = mean x ring size, exact)
    Fm, Fmv = D["F_train_aug"], D["F_val"]; Fs, Fsv = Fm * RING_SIZES, Fmv * RING_SIZES
    for name in (("DecisionTree", "kNN") if "sums" in parts else ()):
        add("means vs sums", "means, unscaled", name, Fm, Fmv, ctx.idx)
        add("means vs sums", "sums, unscaled", name, Fs, Fsv, ctx.idx)
        sc = StandardScaler().fit(Fs); add("means vs sums", "sums, standardised", name, sc.transform(Fs), sc.transform(Fsv), ctx.idx)
        sc = StandardScaler().fit(Fm); add("means vs sums", "means, standardised", name, sc.transform(Fm), sc.transform(Fmv), ctx.idx)
    # C) all 14 rings vs rings 4-13 only
    for name in (("HistGradBoost", "kNN") if "rings" in parts else ()):
        Xtr, Xva, _ = ctx.arrays(name)
        add("ring subset", "all 14 rings", name, Xtr, Xva, ctx.idx)
        add("ring subset", "rings 4-13 only", name, Xtr[:, 4:], Xva[:, 4:], ctx.idx)


if __name__ == "__main__":
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument("--sections", nargs="*", default=["per_digit", "errors", "curve", "seeds", "ablations"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--seed-models", nargs="*", default=["HistGradBoost", "MLP", "RandomForest"])
    p.add_argument("--test-csv", type=Path, default=None)
    p.add_argument("--ablation-parts", nargs="*", default=["aug", "sums", "rings"], choices=["aug", "sums", "rings"])
    p.add_argument("--curve-fixed-iters", action="store_true", help="learning curve without early stopping (constant model capacity)")
    p.add_argument("--quick", action="store_true", help="tiny models/15k rows, only to test the code")
    a = p.parse_args(); RES.mkdir(exist_ok=True); ctx = Ctx(a.quick, a.test_csv); preds = {}
    for sec in a.sections:
        t = time.perf_counter(); print(f"\n===== {sec} =====", flush=True)
        if sec == "per_digit": preds = per_digit(ctx)
        elif sec == "errors": error_examples(ctx, preds)
        elif sec == "curve": learning_curve(ctx, fixed_iters=a.curve_fixed_iters)
        elif sec == "seeds": repeated_seeds(ctx, a.seed_models, a.seeds)
        elif sec == "ablations": ablations(ctx, tuple(a.ablation_parts))
        print(f"({sec}: {time.perf_counter() - t:.0f}s)")
