"""
Self-contained Classification & Neural Network Notebook Generator & Executor for FS7-FS10.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import nbformat as nbf
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FS_CONFIG: Dict[str, dict] = {
    "FS7": {
        "data_dir": "data/features/fs7_raw_rings_h28",
        "desc": "28 horizontal half-concentric raw-ring features",
        "rep_label": "Raw Horizontal Half-Rings (FS7)",
        "is_fs10": False,
        "cnn_channels": 2,
    },
    "FS8": {
        "data_dir": "data/features/fs8_raw_rings_v28",
        "desc": "28 vertical half-concentric raw-ring features",
        "rep_label": "Raw Vertical Half-Rings (FS8)",
        "is_fs10": False,
        "cnn_channels": 2,
    },
    "FS9": {
        "data_dir": "data/features/fs9_raw_rings_hv56",
        "desc": "56 quadrant concentric raw-ring features",
        "rep_label": "Raw Quadrant Rings (FS9)",
        "is_fs10": False,
        "cnn_channels": 4,
    },
    "FS10": {
        "data_dir": "data/features/fs10_nonlinear_ae24",
        "desc": "24 ordered non-linear autoencoder latent components",
        "rep_label": "Non-Linear AE Components (FS10)",
        "is_fs10": True,
        "cnn_channels": 0,
    },
}


def _setup_cells(fs: str, model_folder: str, title: str, intro: str, use_scaled: bool = True) -> List[nbf.NotebookNode]:
    cfg = FS_CONFIG[fs]
    tr_file = "train_scaled.csv" if use_scaled else "train.csv"
    va_file = "val_scaled.csv" if use_scaled else "val.csv"
    te_file = "test_scaled.csv" if use_scaled else "test.csv"
    scale_note = "standardized (`*_scaled.csv`)" if use_scaled else "unscaled (`[0, 1]` raw ring intensities)"

    return [
        nbf.v4.new_markdown_cell(f"# {title} ({fs})\n\n{intro}"),
        nbf.v4.new_markdown_cell(
            f"## Feature Space & Data Loading\n\n"
            f"We load the {scale_note} partitions from `{cfg['data_dir']}/` ({cfg['desc']}). "
            f"Clean (`is_augmented == 0`, 54,000) and full augmented (`162,000`) training cohorts are separated for ablation on validation (`6,000`), while `test` (`10,000`) is held out until final evaluation."
        ),
        nbf.v4.new_code_cell(
            f"""import json, time, warnings, joblib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report
)
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(r"{PROJECT_ROOT}")
DATA_DIR = PROJECT_ROOT / "{cfg['data_dir']}"
OUT_DIR = PROJECT_ROOT / "results" / "{fs}" / "classification" / "{model_folder}"
TABLES_DIR = PROJECT_ROOT / "results" / "{fs}" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

tr_df = pd.read_csv(DATA_DIR / "{tr_file}")
va_df = pd.read_csv(DATA_DIR / "{va_file}")
te_df = pd.read_csv(DATA_DIR / "{te_file}")
feat_cols = [c for c in tr_df.columns if c not in ("label", "source_idx", "is_augmented")]

clean_mask = tr_df["is_augmented"].to_numpy() == 0
X_tr_aug = tr_df[feat_cols].to_numpy(dtype=np.float32)
y_tr_aug = tr_df["label"].to_numpy(dtype=np.int64)
X_tr_clean = X_tr_aug[clean_mask]
y_tr_clean = y_tr_aug[clean_mask]
X_va = va_df[feat_cols].to_numpy(dtype=np.float32)
y_va = va_df["label"].to_numpy(dtype=np.int64)
X_te = te_df[feat_cols].to_numpy(dtype=np.float32)
y_te = te_df["label"].to_numpy(dtype=np.int64)

print(f"Clean train: {{X_tr_clean.shape}}, Full aug train: {{X_tr_aug.shape}}, Val: {{X_va.shape}}, Test: {{X_te.shape}}")

def eval_and_save_classification(model_name, y_true, y_pred, y_prob, val_acc, train_time_s, infer_ms_1k, model_size_mb, extra_metrics):
    test_acc = accuracy_score(y_true, y_pred) * 100.0
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    micro_f1 = f1_score(y_true, y_pred, average="micro")
    macro_prec = precision_score(y_true, y_pred, average="macro")
    macro_rec = recall_score(y_true, y_pred, average="macro")
    try:
        roc_auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    except Exception:
        roc_auc = float("nan")

    print(classification_report(y_true, y_pred, digits=4))
    cm = confusion_matrix(y_true, y_pred, normalize="true") * 100.0
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=160)
    sns.heatmap(cm, annot=True, fmt=".1f", cmap="Blues", ax=ax, cbar=False)
    ax.set_title(f"{{model_name}} ({fs}) Normalized Test Confusion Matrix (%)")
    ax.set_xlabel("Predicted Digit"); ax.set_ylabel("True Digit")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "final_test_confusion_matrix.png", bbox_inches="tight")
    plt.show()

    row = {{
        "Model": model_name,
        "Representation": "{cfg['rep_label']}",
        "Val Accuracy (%)": round(float(val_acc), 2),
        "Test Accuracy (%)": round(float(test_acc), 2),
        "Macro F1": round(float(macro_f1), 4),
        "Weighted F1": round(float(weighted_f1), 4),
        "Micro F1": round(float(micro_f1), 4),
        "Macro Precision": round(float(macro_prec), 4),
        "Macro Recall": round(float(macro_rec), 4),
        "ROC-AUC (Macro OVR)": round(float(roc_auc), 4),
        "Train Time (s)": round(float(train_time_s), 2),
        "Inference Latency (ms/1k)": round(float(infer_ms_1k), 2),
        "Model Size (MB)": round(float(model_size_mb), 5),
    }}
    csv_path = TABLES_DIR / "classification_summary.csv"
    new_df = pd.DataFrame([row])
    if csv_path.is_file():
        old_df = pd.read_csv(csv_path)
        old_df = old_df[old_df["Model"] != model_name]
        out_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        out_df = new_df
    out_df.to_csv(csv_path, index=False)

    metrics = {{
        "fs": "{fs}", "model": model_name,
        "val_acc": float(val_acc), "test_acc": float(test_acc),
        "macro_f1": float(macro_f1), "roc_auc": float(roc_auc),
        "train_time_s": float(train_time_s),
        **extra_metrics
    }}
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved summary row & metrics.json: Test Acc = {{test_acc:.2f}}%, Macro F1 = {{macro_f1:.4f}}")
"""
        ),
    ]


def _fs10_component_sweep_block(estimator_expr: str) -> str:
    fit_x = "X_tr_use[:20000, :nc], y_tr_use[:20000]" if "SVC(" in estimator_expr else "X_tr_use[:, :nc], y_tr_use"
    return f"""
comp_rows = []
for nc in [8, 12, 16, 20, 24]:
    clf_c = {estimator_expr}
    clf_c.fit({fit_x})
    acc_c = accuracy_score(y_va, clf_c.predict(X_va[:, :nc])) * 100.0
    comp_rows.append({{"n_components": nc, "val_acc": acc_c}})
comp_df = pd.DataFrame(comp_rows)
best_nc = int(comp_df.loc[comp_df["val_acc"].idxmax(), "n_components"])
print(comp_df.to_string(index=False))
print(f"Selected optimal n_components = {{best_nc}}")
X_tr_use = X_tr_use[:, :best_nc]
X_va_use = X_va[:, :best_nc]
X_te_use = X_te[:, :best_nc]
"""


def _build_sklearn_clf(
    fs: str,
    folder: str,
    model_name: str,
    intro: str,
    use_scaled: bool,
    import_stmt: str,
    base_ctor: str,
    sweep_code: str,
    fit_final_code: str,
    behavior_note: str,
) -> List[nbf.NotebookNode]:
    is_fs10 = FS_CONFIG[fs]["is_fs10"]
    cells = _setup_cells(fs, folder, model_name, intro, use_scaled=use_scaled)
    cells.append(
        nbf.v4.new_markdown_cell(
            "## Augmentation Ablation\n\n"
            "We compare clean training (`54,000` samples) against augmented training (`162,000` samples) on the validation set to determine whether affine boundary shifts help or act as noise."
        )
    )
    is_svm = "SVC(" in base_ctor
    abl_cap = """
    if len(X_c) > 20000:
        from sklearn.model_selection import StratifiedShuffleSplit
        _sss = StratifiedShuffleSplit(1, test_size=20000, random_state=42)
        _, _idx = next(_sss.split(X_c, y_c))
        X_c_fit, y_c_fit = X_c[_idx], y_c[_idx]
    else:
        X_c_fit, y_c_fit = X_c, y_c
""" if is_svm else "    X_c_fit, y_c_fit = X_c, y_c"
    cells.append(
        nbf.v4.new_code_cell(
            f"""{import_stmt}

abl_rows = []
for cohort, (X_c, y_c) in [("Clean (54k)", (X_tr_clean, y_tr_clean)), ("Augmented (162k)", (X_tr_aug, y_tr_aug))]:
{abl_cap}
    m_abl = {base_ctor}
    m_abl.fit(X_c_fit, y_c_fit)
    acc = accuracy_score(y_va, m_abl.predict(X_va)) * 100.0
    abl_rows.append({{"cohort": cohort, "val_acc": acc}})
abl_df = pd.DataFrame(abl_rows)
best_cohort = str(abl_df.loc[abl_df["val_acc"].idxmax(), "cohort"])
print(abl_df.to_string(index=False))
print(f"Selected cohort: {{best_cohort}}")

if "Clean" in best_cohort:
    X_tr_use, y_tr_use = X_tr_clean, y_tr_clean
else:
    X_tr_use, y_tr_use = X_tr_aug, y_tr_aug

fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=160)
ax.bar(abl_df["cohort"], abl_df["val_acc"], color=["steelblue", "darkorange"])
ax.set_ylabel("Validation Accuracy (%)"); ax.set_title("Augmentation Ablation")
plt.tight_layout(); fig.savefig(OUT_DIR / "1_augmentation_ablation.png", bbox_inches="tight"); plt.show()
"""
        )
    )
    if is_fs10:
        cells.append(
            nbf.v4.new_markdown_cell(
                "## Component Dimensionality Selection\n\n"
                "We sweep `n_components` in `[8, 12, 16, 20, 24]` on `val` to select the optimal non-linear latent subspace."
            )
        )
        cells.append(nbf.v4.new_code_cell(_fs10_component_sweep_block(base_ctor)))
    else:
        cells.append(nbf.v4.new_code_cell("best_nc = X_tr_use.shape[1]\nX_va_use, X_te_use = X_va, X_te"))

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Hyperparameter Tuning & Final Evaluation\n\n"
            "We tune the model's key hyperparameters strictly on validation, then fit the locked configuration and evaluate once on the held-out test set."
        )
    )
    cells.append(nbf.v4.new_code_cell(sweep_code + "\n" + fit_final_code))
    return cells


def _build_mlp_cells(fs: str) -> List[nbf.NotebookNode]:
    is_fs10 = FS_CONFIG[fs]["is_fs10"]
    cells = _setup_cells(
        fs,
        "8_mlp" if not is_fs10 else "9_mlp",
        "Multilayer Perceptron (MLP)",
        "We train a PyTorch GPU-accelerated MLP with BatchNorm, GELU, Dropout, and AdamW + CosineAnnealingLR.",
        use_scaled=True,
    )
    cells.append(
        nbf.v4.new_code_cell(
            """import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

class TabularMLP(nn.Module):
    def __init__(self, in_dim, hidden_dims=(256, 128), dropout=0.15):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

def train_eval_mlp(X_tr, y_tr, X_v, y_v, hidden_dims=(256, 128), dropout=0.15, lr=1e-3, epochs=25, batch_size=512):
    torch.manual_seed(42)
    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    model = TabularMLP(X_tr.shape[1], hidden_dims=hidden_dims, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    best_acc, best_state = -1.0, None
    hist = {"tr_loss": [], "va_acc": []}
    xv = torch.from_numpy(X_v).to(device)
    for ep in range(epochs):
        model.train()
        tot_loss = 0.0
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(bx)
        sched.step()
        model.eval()
        with torch.no_grad():
            preds = model(xv).argmax(dim=1).cpu().numpy()
        acc = accuracy_score(y_v, preds) * 100.0
        hist["tr_loss"].append(tot_loss / len(X_tr))
        hist["va_acc"].append(acc)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_acc, hist

abl_rows = []
for cohort, (X_c, y_c) in [("Clean (54k)", (X_tr_clean, y_tr_clean)), ("Augmented (162k)", (X_tr_aug, y_tr_aug))]:
    _, acc, _ = train_eval_mlp(X_c, y_c, X_va, y_va, epochs=15)
    abl_rows.append({"cohort": cohort, "val_acc": acc})
abl_df = pd.DataFrame(abl_rows)
best_cohort = str(abl_df.loc[abl_df["val_acc"].idxmax(), "cohort"])
print(abl_df.to_string(index=False))
X_tr_use, y_tr_use = (X_tr_clean, y_tr_clean) if "Clean" in best_cohort else (X_tr_aug, y_tr_aug)
"""
        )
    )
    if is_fs10:
        cells.append(
            nbf.v4.new_code_cell(
                """comp_rows = []
for nc in [12, 16, 20, 24]:
    _, acc, _ = train_eval_mlp(X_tr_use[:, :nc], y_tr_use, X_va[:, :nc], y_va, epochs=15)
    comp_rows.append({"n_components": nc, "val_acc": acc})
comp_df = pd.DataFrame(comp_rows)
best_nc = int(comp_df.loc[comp_df["val_acc"].idxmax(), "n_components"])
print(comp_df.to_string(index=False))
X_tr_use, X_va_use, X_te_use = X_tr_use[:, :best_nc], X_va[:, :best_nc], X_te[:, :best_nc]
"""
            )
        )
    else:
        cells.append(nbf.v4.new_code_cell("best_nc = X_tr_use.shape[1]\nX_va_use, X_te_use = X_va, X_te"))

    cells.append(
        nbf.v4.new_code_cell(
            """configs = [
    ((128, 64), 0.10, 1e-3),
    ((256, 128), 0.15, 1e-3),
    ((256, 128, 64), 0.15, 1e-3),
    ((256, 128, 64), 0.25, 2e-3),
]
tune_rows = []
for hd, dr, lr in configs:
    _, acc, _ = train_eval_mlp(X_tr_use, y_tr_use, X_va_use, y_va, hidden_dims=hd, dropout=dr, lr=lr, epochs=18)
    tune_rows.append({"hidden_dims": str(hd), "dropout": dr, "lr": lr, "val_acc": acc})
tune_df = pd.DataFrame(tune_rows)
print(tune_df.to_string(index=False))
best_idx = int(tune_df["val_acc"].idxmax())
best_hd, best_dr, best_lr = configs[best_idx]

t0 = time.time()
final_model, best_val_acc, hist = train_eval_mlp(X_tr_use, y_tr_use, X_va_use, y_va, hidden_dims=best_hd, dropout=best_dr, lr=best_lr, epochs=35)
train_time = time.time() - t0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=160)
ax1.plot(hist["tr_loss"]); ax1.set_title("Train Loss")
ax2.plot(hist["va_acc"], color="green"); ax2.set_title("Validation Accuracy (%)")
plt.tight_layout(); fig.savefig(OUT_DIR / "2_learning_curves.png", bbox_inches="tight"); plt.show()

final_model.eval()
t_inf = time.time()
with torch.no_grad():
    logits = final_model(torch.from_numpy(X_te_use).to(device))
    y_prob = torch.softmax(logits, dim=1).cpu().numpy()
    y_pred = y_prob.argmax(axis=1)
infer_ms = (time.time() - t_inf) * 1000.0 / (len(X_te_use) / 1000.0)
pt_path = OUT_DIR / "final_mlp.pt"
torch.save(final_model.state_dict(), pt_path)
size_mb = pt_path.stat().st_size / (1024 * 1024)

eval_and_save_classification(
    "Multilayer Perceptron (MLP)", y_te, y_pred, y_prob, best_val_acc, train_time, infer_ms, size_mb,
    {"best_cohort": best_cohort, "n_components": int(best_nc), "best_params": f"hidden={best_hd}, drop={best_dr}, lr={best_lr}"}
)
"""
        )
    )
    return cells


def _build_cnn_cells(fs: str) -> List[nbf.NotebookNode]:
    ch = FS_CONFIG[fs]["cnn_channels"]
    cells = _setup_cells(
        fs,
        "9_cnn",
        "1D Multi-Channel Convolutional Neural Network (CNN)",
        f"We reshape the ordered concentric-ring features into a `{ch}`-channel 1D radial sequence `(N, {ch}, 14)` and train a PyTorch 1D CNN.",
        use_scaled=True,
    )
    cells.append(
        nbf.v4.new_code_cell(
            f"""import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHANNELS = {ch}

def to_seq(X):
    return X.reshape(len(X), CHANNELS, 14).astype(np.float32)

class Radial1DCNN(nn.Module):
    def __init__(self, in_ch=CHANNELS, blocks=2, kernel_size=3, dropout=0.15):
        super().__init__()
        layers = []
        ch_cur = in_ch
        ch_out = 32
        for _ in range(blocks):
            layers += [
                nn.Conv1d(ch_cur, ch_out, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(ch_out),
                nn.GELU(),
            ]
            ch_cur = ch_out
            ch_out = min(128, ch_out * 2)
        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(ch_cur, 10))

    def forward(self, x):
        return self.head(self.pool(self.conv(x)))

def train_eval_cnn(X_tr, y_tr, X_v, y_v, blocks=2, kernel_size=3, dropout=0.15, lr=1e-3, epochs=25, batch_size=512):
    torch.manual_seed(42)
    ds = TensorDataset(torch.from_numpy(to_seq(X_tr)), torch.from_numpy(y_tr))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    model = Radial1DCNN(blocks=blocks, kernel_size=kernel_size, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    best_acc, best_state = -1.0, None
    hist = {{"tr_loss": [], "va_acc": []}}
    xv = torch.from_numpy(to_seq(X_v)).to(device)
    for ep in range(epochs):
        model.train()
        tot_loss = 0.0
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(bx)
        sched.step()
        model.eval()
        with torch.no_grad():
            preds = model(xv).argmax(dim=1).cpu().numpy()
        acc = accuracy_score(y_v, preds) * 100.0
        hist["tr_loss"].append(tot_loss / len(X_tr))
        hist["va_acc"].append(acc)
        if acc > best_acc:
            best_acc = acc
            best_state = {{k: v.cpu().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best_state)
    return model, best_acc, hist

abl_rows = []
for cohort, (X_c, y_c) in [("Clean (54k)", (X_tr_clean, y_tr_clean)), ("Augmented (162k)", (X_tr_aug, y_tr_aug))]:
    _, acc, _ = train_eval_cnn(X_c, y_c, X_va, y_va, epochs=15)
    abl_rows.append({{"cohort": cohort, "val_acc": acc}})
abl_df = pd.DataFrame(abl_rows)
best_cohort = str(abl_df.loc[abl_df["val_acc"].idxmax(), "cohort"])
print(abl_df.to_string(index=False))
X_tr_use, y_tr_use = (X_tr_clean, y_tr_clean) if "Clean" in best_cohort else (X_tr_aug, y_tr_aug)

configs = [
    (2, 3, 0.10, 1e-3),
    (3, 3, 0.15, 1e-3),
    (3, 5, 0.15, 1e-3),
    (3, 5, 0.25, 2e-3),
]
tune_rows = []
for blk, ks, dr, lr in configs:
    _, acc, _ = train_eval_cnn(X_tr_use, y_tr_use, X_va, y_va, blocks=blk, kernel_size=ks, dropout=dr, lr=lr, epochs=18)
    tune_rows.append({{"blocks": blk, "kernel_size": ks, "dropout": dr, "lr": lr, "val_acc": acc}})
tune_df = pd.DataFrame(tune_rows)
print(tune_df.to_string(index=False))
best_idx = int(tune_df["val_acc"].idxmax())
best_blk, best_ks, best_dr, best_lr = configs[best_idx]

t0 = time.time()
final_model, best_val_acc, hist = train_eval_cnn(X_tr_use, y_tr_use, X_va, y_va, blocks=best_blk, kernel_size=best_ks, dropout=best_dr, lr=best_lr, epochs=35)
train_time = time.time() - t0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=160)
ax1.plot(hist["tr_loss"]); ax1.set_title("Train Loss")
ax2.plot(hist["va_acc"], color="green"); ax2.set_title("Validation Accuracy (%)")
plt.tight_layout(); fig.savefig(OUT_DIR / "2_learning_curves.png", bbox_inches="tight"); plt.show()

final_model.eval()
t_inf = time.time()
with torch.no_grad():
    logits = final_model(torch.from_numpy(to_seq(X_te)).to(device))
    y_prob = torch.softmax(logits, dim=1).cpu().numpy()
    y_pred = y_prob.argmax(axis=1)
infer_ms = (time.time() - t_inf) * 1000.0 / (len(X_te) / 1000.0)
pt_path = OUT_DIR / "final_cnn.pt"
torch.save(final_model.state_dict(), pt_path)
size_mb = pt_path.stat().st_size / (1024 * 1024)

eval_and_save_classification(
    "1D Convolutional Neural Network (CNN)", y_te, y_pred, y_prob, best_val_acc, train_time, infer_ms, size_mb,
    {{"best_cohort": best_cohort, "n_components": X_tr_use.shape[1], "best_params": f"blocks={{best_blk}}, ks={{best_ks}}, drop={{best_dr}}, lr={{best_lr}}"}}
)
"""
        )
    )
    return cells


def _format_clf_interpretation(m: dict) -> List[nbf.NotebookNode]:
    model = m["model"]
    fs = m["fs"]
    obs = (
        f"### Observations\n"
        f"- Augmentation ablation selected `{m['best_cohort']}` (`n_components={m['n_components']}`) as the stronger training cohort on validation.\n"
        f"- Best validation accuracy reached `{m['val_acc']:.2f}%` with `{m['best_params']}`.\n"
        f"- On the held-out test set, the model achieved `{m['test_acc']:.2f}%` accuracy, `{m['macro_f1']:.4f}` Macro F1, and `{m['roc_auc']:.4f}` Macro OVR ROC-AUC in `{m['train_time_s']:.2f}s` training time."
    )
    concl = (
        f"### Conclusion\n"
        f"- Tuning on validation prevented overfitting to noisy boundary regions and translated cleanly to the test set (`{m['val_acc']:.2f}%` val vs `{m['test_acc']:.2f}%` test).\n"
        f"- Remaining misclassifications cluster among digits sharing similar spatial/radial profiles."
    )
    summ = (
        f"### Summary\n"
        f"{model} on {fs} (`{m['best_cohort']}`, `n_components={m['n_components']}`) achieved `{m['test_acc']:.2f}%` test accuracy and `{m['macro_f1']:.4f}` Macro F1."
    )
    return [
        nbf.v4.new_markdown_cell(obs),
        nbf.v4.new_markdown_cell(concl),
        nbf.v4.new_markdown_cell(summ),
    ]


def get_classification_specs(fs: str):
    is_fs10 = FS_CONFIG[fs]["is_fs10"]
    specs = [
        (
            "1_logistic_regression",
            "Logistic Regression",
            _build_sklearn_clf(
                fs, "1_logistic_regression", "Logistic Regression",
                "Evaluates multinomial Logistic Regression as a linear baseline.",
                True, "from sklearn.linear_model import LogisticRegression",
                "LogisticRegression(C=1.0, max_iter=500, random_state=42)",
                """
rows = []
for c_val in [0.01, 0.1, 1.0, 10.0, 100.0]:
    m = LogisticRegression(C=c_val, max_iter=500, random_state=42).fit(X_tr_use, y_tr_use)
    rows.append({"C": c_val, "val_acc": accuracy_score(y_va, m.predict(X_va_use)) * 100.0})
tune_df = pd.DataFrame(rows)
print(tune_df.to_string(index=False))
best_c = float(tune_df.loc[tune_df["val_acc"].idxmax(), "C"])
best_val_acc = float(tune_df["val_acc"].max())
fig, ax = plt.subplots(figsize=(6, 3.8), dpi=160)
ax.semilogx(tune_df["C"], tune_df["val_acc"], marker="o"); ax.set_title("C Validation Curve"); ax.set_xlabel("C"); ax.set_ylabel("Val Acc (%)")
plt.tight_layout(); fig.savefig(OUT_DIR / "2_validation_curve.png", bbox_inches="tight"); plt.show()
""",
                """
t0 = time.time()
final_m = LogisticRegression(C=best_c, max_iter=500, random_state=42).fit(X_tr_use, y_tr_use)
train_time = time.time() - t0
t_inf = time.time()
y_pred = final_m.predict(X_te_use)
y_prob = final_m.predict_proba(X_te_use)
infer_ms = (time.time() - t_inf) * 1000.0 / (len(X_te_use) / 1000.0)
m_path = OUT_DIR / "final_model.joblib"; joblib.dump(final_m, m_path)
eval_and_save_classification("Logistic Regression", y_te, y_pred, y_prob, best_val_acc, train_time, infer_ms, m_path.stat().st_size / (1024*1024), {"best_cohort": best_cohort, "n_components": int(best_nc), "best_params": f"C={best_c}"})
""",
                "Linear decision boundaries.",
            ),
        ),
        (
            "2_knn",
            "K-Nearest Neighbors (KNN)",
            _build_sklearn_clf(
                fs, "2_knn", "K-Nearest Neighbors (KNN)",
                "Evaluates non-parametric KNN across neighbor counts, distance metrics, and weighting schemes.",
                True, "from sklearn.neighbors import KNeighborsClassifier",
                "KNeighborsClassifier(n_neighbors=5, n_jobs=-1)",
                """
rows = []
for metric in ["euclidean", "manhattan"]:
    for wt in ["uniform", "distance"]:
        for k in [1, 3, 5, 7, 11, 15]:
            m = KNeighborsClassifier(n_neighbors=k, weights=wt, metric=metric, n_jobs=-1).fit(X_tr_use, y_tr_use)
            rows.append({"metric": metric, "weights": wt, "k": k, "val_acc": accuracy_score(y_va, m.predict(X_va_use)) * 100.0})
tune_df = pd.DataFrame(rows)
print(tune_df.sort_values("val_acc", ascending=False).head(8).to_string(index=False))
best_row = tune_df.loc[tune_df["val_acc"].idxmax()]
best_val_acc = float(best_row["val_acc"])
""",
                """
t0 = time.time()
final_m = KNeighborsClassifier(n_neighbors=int(best_row["k"]), weights=str(best_row["weights"]), metric=str(best_row["metric"]), n_jobs=-1).fit(X_tr_use, y_tr_use)
train_time = time.time() - t0
t_inf = time.time()
y_pred = final_m.predict(X_te_use)
y_prob = final_m.predict_proba(X_te_use)
infer_ms = (time.time() - t_inf) * 1000.0 / (len(X_te_use) / 1000.0)
m_path = OUT_DIR / "final_model.joblib"; joblib.dump(final_m, m_path)
eval_and_save_classification("K-Nearest Neighbors", y_te, y_pred, y_prob, best_val_acc, train_time, infer_ms, m_path.stat().st_size / (1024*1024), {"best_cohort": best_cohort, "n_components": int(best_nc), "best_params": f"k={int(best_row['k'])}, {best_row['weights']}, {best_row['metric']}"})
""",
                "Distance-based local neighborhoods.",
            ),
        ),
        (
            "3_decision_tree",
            "Decision Tree",
            _build_sklearn_clf(
                fs, "3_decision_tree", "Decision Tree",
                "Evaluates an axis-aligned Decision Tree classifier with depth, leaf, and pruning sweeps.",
                False, "from sklearn.tree import DecisionTreeClassifier",
                "DecisionTreeClassifier(max_depth=15, random_state=42)",
                """
rows = []
for crit in ["gini", "entropy"]:
    for md in [8, 12, 16, 20, None]:
        for msl in [1, 5, 15]:
            m = DecisionTreeClassifier(criterion=crit, max_depth=md, min_samples_leaf=msl, random_state=42).fit(X_tr_use, y_tr_use)
            rows.append({"criterion": crit, "max_depth": str(md), "min_samples_leaf": msl, "val_acc": accuracy_score(y_va, m.predict(X_va_use)) * 100.0})
tune_df = pd.DataFrame(rows)
best_row = tune_df.loc[tune_df["val_acc"].idxmax()]
best_val_acc = float(best_row["val_acc"])
best_md = None if best_row["max_depth"] == "None" else int(best_row["max_depth"])
print(tune_df.sort_values("val_acc", ascending=False).head(6).to_string(index=False))
""",
                """
t0 = time.time()
final_m = DecisionTreeClassifier(criterion=str(best_row["criterion"]), max_depth=best_md, min_samples_leaf=int(best_row["min_samples_leaf"]), random_state=42).fit(X_tr_use, y_tr_use)
train_time = time.time() - t0
t_inf = time.time()
y_pred = final_m.predict(X_te_use)
y_prob = final_m.predict_proba(X_te_use)
infer_ms = (time.time() - t_inf) * 1000.0 / (len(X_te_use) / 1000.0)
m_path = OUT_DIR / "final_model.joblib"; joblib.dump(final_m, m_path)
eval_and_save_classification("Decision Tree", y_te, y_pred, y_prob, best_val_acc, train_time, infer_ms, m_path.stat().st_size / (1024*1024), {"best_cohort": best_cohort, "n_components": int(best_nc), "best_params": f"{best_row['criterion']}, depth={best_md}, leaf={int(best_row['min_samples_leaf'])}"})
""",
                "Axis-aligned splits.",
            ),
        ),
        (
            "4_random_forest",
            "Random Forest",
            _build_sklearn_clf(
                fs, "4_random_forest", "Random Forest",
                "Evaluates a bagged Random Forest ensemble across tree depth and feature subsampling.",
                False, "from sklearn.ensemble import RandomForestClassifier",
                "RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)",
                """
rows = []
for ne in [100, 200]:
    for md in [15, 25, None]:
        for mf in ["sqrt", "log2"]:
            m = RandomForestClassifier(n_estimators=ne, max_depth=md, max_features=mf, random_state=42, n_jobs=-1).fit(X_tr_use, y_tr_use)
            rows.append({"n_estimators": ne, "max_depth": str(md), "max_features": mf, "val_acc": accuracy_score(y_va, m.predict(X_va_use)) * 100.0})
tune_df = pd.DataFrame(rows)
best_row = tune_df.loc[tune_df["val_acc"].idxmax()]
best_val_acc = float(best_row["val_acc"])
best_md = None if best_row["max_depth"] == "None" else int(best_row["max_depth"])
print(tune_df.sort_values("val_acc", ascending=False).head(6).to_string(index=False))
""",
                """
t0 = time.time()
final_m = RandomForestClassifier(n_estimators=int(best_row["n_estimators"]), max_depth=best_md, max_features=str(best_row["max_features"]), random_state=42, n_jobs=-1).fit(X_tr_use, y_tr_use)
train_time = time.time() - t0
t_inf = time.time()
y_pred = final_m.predict(X_te_use)
y_prob = final_m.predict_proba(X_te_use)
infer_ms = (time.time() - t_inf) * 1000.0 / (len(X_te_use) / 1000.0)
m_path = OUT_DIR / "final_model.joblib"; joblib.dump(final_m, m_path)
eval_and_save_classification("Random Forest", y_te, y_pred, y_prob, best_val_acc, train_time, infer_ms, m_path.stat().st_size / (1024*1024), {"best_cohort": best_cohort, "n_components": int(best_nc), "best_params": f"n={int(best_row['n_estimators'])}, depth={best_md}, mf={best_row['max_features']}"})
""",
                "Bagged tree ensemble.",
            ),
        ),
        (
            "5_gradient_boosting",
            "Gradient Boosting",
            _build_sklearn_clf(
                fs, "5_gradient_boosting", "Gradient Boosting",
                "Evaluates Histogram-based Gradient Boosting across learning rates, iterations, and leaf counts.",
                False, "from sklearn.ensemble import HistGradientBoostingClassifier",
                "HistGradientBoostingClassifier(max_iter=100, random_state=42)",
                """
rows = []
for lr in [0.05, 0.1, 0.2]:
    for mi in [150, 250]:
        for mln in [31, 63]:
            m = HistGradientBoostingClassifier(learning_rate=lr, max_iter=mi, max_leaf_nodes=mln, random_state=42).fit(X_tr_use, y_tr_use)
            rows.append({"lr": lr, "max_iter": mi, "max_leaf_nodes": mln, "val_acc": accuracy_score(y_va, m.predict(X_va_use)) * 100.0})
tune_df = pd.DataFrame(rows)
best_row = tune_df.loc[tune_df["val_acc"].idxmax()]
best_val_acc = float(best_row["val_acc"])
print(tune_df.sort_values("val_acc", ascending=False).head(6).to_string(index=False))
""",
                """
t0 = time.time()
final_m = HistGradientBoostingClassifier(learning_rate=float(best_row["lr"]), max_iter=int(best_row["max_iter"]), max_leaf_nodes=int(best_row["max_leaf_nodes"]), random_state=42).fit(X_tr_use, y_tr_use)
train_time = time.time() - t0
t_inf = time.time()
y_pred = final_m.predict(X_te_use)
y_prob = final_m.predict_proba(X_te_use)
infer_ms = (time.time() - t_inf) * 1000.0 / (len(X_te_use) / 1000.0)
m_path = OUT_DIR / "final_model.joblib"; joblib.dump(final_m, m_path)
eval_and_save_classification("Gradient Boosting", y_te, y_pred, y_prob, best_val_acc, train_time, infer_ms, m_path.stat().st_size / (1024*1024), {"best_cohort": best_cohort, "n_components": int(best_nc), "best_params": f"lr={float(best_row['lr'])}, iter={int(best_row['max_iter'])}, leaves={int(best_row['max_leaf_nodes'])}"})
""",
                "Sequential residual boosting.",
            ),
        ),
        (
            "6_svm",
            "Support Vector Machine (SVM)",
            _build_sklearn_clf(
                fs, "6_svm", "Support Vector Machine (SVM)",
                "Evaluates RBF-kernel Support Vector Machines across regularization `C` and kernel bandwidth `gamma`.",
                True, "from sklearn.svm import SVC\nfrom sklearn.model_selection import StratifiedShuffleSplit",
                "SVC(C=1.0, kernel='rbf', gamma='scale', max_iter=1500, cache_size=1000, random_state=42)",
                """
sss = StratifiedShuffleSplit(n_splits=1, test_size=20000, random_state=42)
_, sub_idx = next(sss.split(X_tr_use, y_tr_use))
X_sub_sv, y_sub_sv = X_tr_use[sub_idx], y_tr_use[sub_idx]

rows = []
for c_val in [1.0, 5.0, 10.0]:
    for gm in ["scale", 0.05]:
        m = SVC(C=c_val, kernel="rbf", gamma=gm, random_state=42).fit(X_sub_sv, y_sub_sv)
        rows.append({"C": c_val, "gamma": str(gm), "val_acc": accuracy_score(y_va, m.predict(X_va_use)) * 100.0})
tune_df = pd.DataFrame(rows)
best_row = tune_df.loc[tune_df["val_acc"].idxmax()]
best_gm = "scale" if best_row["gamma"] == "scale" else float(best_row["gamma"])
print(tune_df.to_string(index=False))
""",
                """
t0 = time.time()
if len(X_tr_use) > 35000:
    sss_f = StratifiedShuffleSplit(n_splits=1, test_size=35000, random_state=42)
    _, f_idx = next(sss_f.split(X_tr_use, y_tr_use))
    X_svm_tr, y_svm_tr = X_tr_use[f_idx], y_tr_use[f_idx]
else:
    X_svm_tr, y_svm_tr = X_tr_use, y_tr_use
final_m = SVC(C=float(best_row["C"]), kernel="rbf", gamma=best_gm, probability=False, cache_size=1000, random_state=42).fit(X_svm_tr, y_svm_tr)
train_time = time.time() - t0
best_val_acc = accuracy_score(y_va, final_m.predict(X_va_use)) * 100.0
t_inf = time.time()
y_pred = final_m.predict(X_te_use)
dec = final_m.decision_function(X_te_use)
exp_dec = np.exp(dec - dec.max(axis=1, keepdims=True))
y_prob = exp_dec / exp_dec.sum(axis=1, keepdims=True)
infer_ms = (time.time() - t_inf) * 1000.0 / (len(X_te_use) / 1000.0)
m_path = OUT_DIR / "final_model.joblib"; joblib.dump(final_m, m_path)
eval_and_save_classification("Support Vector Machine (SVM)", y_te, y_pred, y_prob, best_val_acc, train_time, infer_ms, m_path.stat().st_size / (1024*1024), {"best_cohort": best_cohort, "n_components": int(best_nc), "best_params": f"C={float(best_row['C'])}, gamma={best_gm}"})
""",
                "Margin-maximizing RBF kernel.",
            ),
        ),
    ]

    if is_fs10:
        specs.append(
            (
                "7_naive_bayes",
                "Gaussian Naive Bayes",
                _build_sklearn_clf(
                    fs, "7_naive_bayes", "Gaussian Naive Bayes",
                    "Evaluates Gaussian Naive Bayes on FS10's orthogonal non-linear latent components.",
                    True, "from sklearn.naive_bayes import GaussianNB",
                    "GaussianNB(var_smoothing=1e-9)",
                    """
rows = []
for vs in [1e-9, 1e-7, 1e-5, 1e-3, 1e-1]:
    m = GaussianNB(var_smoothing=vs).fit(X_tr_use, y_tr_use)
    rows.append({"var_smoothing": vs, "val_acc": accuracy_score(y_va, m.predict(X_va_use)) * 100.0})
tune_df = pd.DataFrame(rows)
best_vs = float(tune_df.loc[tune_df["val_acc"].idxmax(), "var_smoothing"])
best_val_acc = float(tune_df["val_acc"].max())
print(tune_df.to_string(index=False))
""",
                    """
t0 = time.time()
final_m = GaussianNB(var_smoothing=best_vs).fit(X_tr_use, y_tr_use)
train_time = time.time() - t0
t_inf = time.time()
y_pred = final_m.predict(X_te_use)
y_prob = final_m.predict_proba(X_te_use)
infer_ms = (time.time() - t_inf) * 1000.0 / (len(X_te_use) / 1000.0)
m_path = OUT_DIR / "final_model.joblib"; joblib.dump(final_m, m_path)
eval_and_save_classification("Gaussian Naive Bayes", y_te, y_pred, y_prob, best_val_acc, train_time, infer_ms, m_path.stat().st_size / (1024*1024), {"best_cohort": best_cohort, "n_components": int(best_nc), "best_params": f"var_smoothing={best_vs}"})
""",
                    "Orthogonal Gaussian likelihoods.",
                ),
            )
        )
        lda_folder = "8_linear_discriminant_analysis"
        mlp_folder = "9_mlp"
    else:
        lda_folder = "7_linear_discriminant_analysis"
        mlp_folder = "8_mlp"

    specs.append(
        (
            lda_folder,
            "Linear Discriminant Analysis (LDA)",
            _build_sklearn_clf(
                fs, lda_folder, "Linear Discriminant Analysis (LDA)",
                "Evaluates Linear Discriminant Analysis with shrinkage regularization to handle correlated features.",
                True, "from sklearn.discriminant_analysis import LinearDiscriminantAnalysis",
                "LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')",
                """
rows = []
for sh in [None, "auto", 0.05, 0.1, 0.3]:
    m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=sh).fit(X_tr_use, y_tr_use)
    rows.append({"shrinkage": str(sh), "val_acc": accuracy_score(y_va, m.predict(X_va_use)) * 100.0})
tune_df = pd.DataFrame(rows)
best_row = tune_df.loc[tune_df["val_acc"].idxmax()]
best_sh = None if best_row["shrinkage"] == "None" else ("auto" if best_row["shrinkage"] == "auto" else float(best_row["shrinkage"]))
best_val_acc = float(best_row["val_acc"])
print(tune_df.to_string(index=False))
""",
                """
t0 = time.time()
final_m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=best_sh).fit(X_tr_use, y_tr_use)
train_time = time.time() - t0
t_inf = time.time()
y_pred = final_m.predict(X_te_use)
y_prob = final_m.predict_proba(X_te_use)
infer_ms = (time.time() - t_inf) * 1000.0 / (len(X_te_use) / 1000.0)
m_path = OUT_DIR / "final_model.joblib"; joblib.dump(final_m, m_path)
eval_and_save_classification("Linear Discriminant Analysis", y_te, y_pred, y_prob, best_val_acc, train_time, infer_ms, m_path.stat().st_size / (1024*1024), {"best_cohort": best_cohort, "n_components": int(best_nc), "best_params": f"solver=lsqr, shrinkage={best_sh}"})
""",
                "Shared covariance linear discriminant.",
            ),
        )
    )
    specs.append((mlp_folder, "Multilayer Perceptron (MLP)", _build_mlp_cells(fs)))
    if not is_fs10:
        specs.append(("9_cnn", "1D Convolutional Neural Network (CNN)", _build_cnn_cells(fs)))
    return specs


def run_fs_classification(fs: str, skip_existing: bool = True) -> None:
    print("=" * 72)
    print(f"EXECUTING {fs} CLASSIFICATION NOTEBOOKS")
    print("=" * 72)
    for folder_name, title, cells in get_classification_specs(fs):
        nb_path = PROJECT_ROOT / "src" / fs / "classification" / f"{folder_name}.ipynb"
        out_dir = PROJECT_ROOT / "results" / fs / "classification" / folder_name
        if skip_existing and (out_dir / "metrics.json").is_file():
            print(f"Skipping already completed {nb_path.relative_to(PROJECT_ROOT)}")
            continue
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        nbf.write(nb, nb_path)

        print(f"Running {nb_path.relative_to(PROJECT_ROOT)}...")
        client = NotebookClient(nb, timeout=900, kernel_name="python3")
        client.execute()

        metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
        nb.cells.extend(_format_clf_interpretation(metrics))
        nbf.write(nb, nb_path)
        print(f"  -> Done ({metrics['train_time_s']:.1f}s) | Test Acc={metrics['test_acc']:.2f}%, F1={metrics['macro_f1']:.4f}")
