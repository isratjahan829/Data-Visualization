"""Comparative analysis of ML algorithms for multi-disease detection.

Runs nine classifiers on five public clinical / EHR-derived datasets with
repeated stratified 10-fold cross-validation, then writes result tables and
figures used by the IEEE conference paper in ../paper.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
FIG = ROOT.parent / "paper" / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42


# ---------------------------------------------------------------- datasets
def load_heart():
    df = pd.read_csv(DATA / "heart.csv", encoding="utf-8-sig")
    y = df.pop("target").astype(int)
    cat = ["cp", "restecg", "slope", "ca", "thal"]
    df[cat] = df[cat].astype(str)
    return df, y, cat


def load_diabetes():
    cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DPF", "Age", "Outcome"]
    df = pd.read_csv(DATA / "diabetes.csv", header=None, names=cols)
    # physiologically impossible zeros are missing values
    for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        df.loc[df[c] == 0, c] = np.nan
    y = df.pop("Outcome").astype(int)
    return df, y, []


def load_ckd():
    df = pd.read_csv(DATA / "ckd.csv").drop(columns="id")
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].str.strip().replace({"?": np.nan, "": np.nan})
    y = (df.pop("class") == "ckd").astype(int)
    num = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot",
           "hemo", "pcv", "wc", "rc"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    cat = [c for c in df.columns if c not in num]
    return df, y, cat


def load_liver():
    df = pd.read_csv(DATA / "liver.csv")
    y = (df.pop("Dataset") == 1).astype(int)  # 1 = liver patient
    return df, y, ["Gender"]


def load_breast():
    d = load_breast_cancer(as_frame=True)
    y = (d.target == 0).astype(int)  # 1 = malignant
    return d.data, y, []


DATASETS = {
    "Heart (Cleveland)": load_heart,
    "Diabetes (Pima)": load_diabetes,
    "CKD": load_ckd,
    "Liver (ILPD)": load_liver,
    "Breast cancer (WDBC)": load_breast,
}


def models():
    return {
        "LR": LogisticRegression(max_iter=2000, random_state=SEED),
        "NB": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "DT": DecisionTreeClassifier(max_depth=6, random_state=SEED),
        "SVM": SVC(kernel="rbf", C=1.0, probability=True, random_state=SEED),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                             max_iter=1000, early_stopping=True,
                             random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=300, random_state=SEED,
                                     n_jobs=-1),
        "XGB": XGBClassifier(n_estimators=300, max_depth=4,
                             learning_rate=0.05, subsample=0.9,
                             colsample_bytree=0.8, eval_metric="logloss",
                             random_state=SEED, n_jobs=4),
        "LGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05,
                               num_leaves=15, random_state=SEED,
                               verbose=-1, n_jobs=4),
    }


def preprocessor(X, cat):
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore",
                                               sparse_output=False))]), cat),
    ])


# ---------------------------------------------------------------- experiment
def main():
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=SEED)
    rows, summary, roc_store = [], [], {}
    for dname, loader in DATASETS.items():
        X, y, cat = loader()
        summary.append(dict(dataset=dname, n=len(X), features=X.shape[1],
                            positive=int(y.sum()),
                            pos_rate=round(y.mean() * 100, 1),
                            missing_pct=round(X.isna().mean().mean() * 100, 1)))
        print(f"\n== {dname}: {X.shape}, positives={y.mean():.2%}")
        for mname, est in models().items():
            pipe = Pipeline([("pre", preprocessor(X, cat)), ("clf", est)])
            oof = np.zeros((cv.n_repeats, len(y)))
            t0 = time.time()
            for k, (tr, te) in enumerate(cv.split(X, y)):
                pipe.fit(X.iloc[tr], y.iloc[tr])
                p = pipe.predict_proba(X.iloc[te])[:, 1]
                oof[k // 10, te] = p
                yh = (p >= 0.5).astype(int)
                yt = y.iloc[te]
                rows.append(dict(dataset=dname, model=mname, fold=k,
                                 acc=accuracy_score(yt, yh),
                                 prec=precision_score(yt, yh, zero_division=0),
                                 rec=recall_score(yt, yh),
                                 f1=f1_score(yt, yh),
                                 auc=roc_auc_score(yt, p),
                                 mcc=matthews_corrcoef(yt, yh)))
            roc_store[(dname, mname)] = oof[0]
            r = pd.DataFrame([x for x in rows if x["dataset"] == dname
                              and x["model"] == mname])
            print(f"  {mname:5s} acc={r.acc.mean():.3f} f1={r.f1.mean():.3f} "
                  f"auc={r.auc.mean():.3f} ({time.time()-t0:.1f}s)")

    folds = pd.DataFrame(rows)
    folds.to_csv(OUT / "fold_metrics.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "dataset_summary.csv", index=False)
    mean = folds.groupby(["dataset", "model"]).mean(numeric_only=True)\
        .drop(columns="fold")
    std = folds.groupby(["dataset", "model"]).std(numeric_only=True)\
        .drop(columns="fold")
    mean.to_csv(OUT / "mean_metrics.csv")
    std.to_csv(OUT / "std_metrics.csv")

    order = list(models().keys())
    dnames = list(DATASETS.keys())

    # ---- statistics: Friedman over 15 (dataset x metric?) -> use per-fold
    # blocks: each (dataset, fold) is a block, AUC is the score.
    stats_out = {}
    for metric in ["auc", "f1", "acc"]:
        piv = folds.pivot_table(index=["dataset", "fold"], columns="model",
                                values=metric)[order]
        chi, p = stats.friedmanchisquare(*[piv[m] for m in order])
        ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
        stats_out[metric] = dict(chi2=float(chi), p=float(p),
                                 avg_rank=ranks.round(3).to_dict())
        # dataset-level ranks (5 blocks) for the Nemenyi CD diagram
        dpiv = mean[metric].unstack()[order]
        dranks = dpiv.rank(axis=1, ascending=False).mean()
        stats_out[metric]["dataset_level_rank"] = dranks.round(2).to_dict()
    # Wilcoxon: best model vs others on AUC across all 150 blocks
    piv = folds.pivot_table(index=["dataset", "fold"], columns="model",
                            values="auc")[order]
    best = piv.mean().idxmax()
    wil = {}
    for m in order:
        if m == best:
            continue
        s, p = stats.wilcoxon(piv[best], piv[m])
        wil[m] = float(p)
    # Holm correction
    items = sorted(wil.items(), key=lambda kv: kv[1])
    holm, k = {}, len(items)
    running = 0
    for i, (m, p) in enumerate(items):
        running = max(running, min(1, (k - i) * p))
        holm[m] = running
    stats_out["wilcoxon_auc_vs_best"] = dict(best=best, raw=wil, holm=holm)
    json.dump(stats_out, open(OUT / "stats.json", "w"), indent=2)
    print(json.dumps(stats_out, indent=2))

    # ---------------------------------------------------------------- figures
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    # Fig: AUC heatmap
    auc = mean["auc"].unstack().loc[dnames, order]
    fig, ax = plt.subplots(figsize=(7.0, 1.9))
    im = ax.imshow(auc.values, cmap="Blues", vmin=0.6, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(order)), order)
    ax.set_yticks(range(len(dnames)), dnames)
    for i in range(auc.shape[0]):
        for j in range(auc.shape[1]):
            v = auc.values[i, j]
            ax.text(j, i, f"{v:.3f}"[1:], ha="center", va="center", fontsize=7,
                    color="white" if v > 0.88 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.tight_layout()
    fig.savefig(FIG / "auc_heatmap.pdf")
    fig.savefig(FIG / "auc_heatmap.png", dpi=200)
    plt.close(fig)

    # Fig: ROC curves (first repeat OOF) for each dataset, 4 models shown
    show = ["LR", "SVM", "RF", "XGB", "NB"]
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 1.75), sharey=True)
    for ax, d in zip(axes, dnames):
        X, y, _ = DATASETS[d]()
        for m in show:
            fpr, tpr, _ = roc_curve(y, roc_store[(d, m)])
            ax.plot(fpr, tpr, lw=1, label=m)
        ax.plot([0, 1], [0, 1], "k:", lw=0.6)
        ax.set_title(d, fontsize=7)
        ax.set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[-1].legend(fontsize=5.5, loc="lower right", frameon=False)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.24, top=0.88,
                        wspace=0.12)
    fig.savefig(FIG / "roc_curves.pdf")
    fig.savefig(FIG / "roc_curves.png", dpi=200)
    plt.close(fig)

    # Fig: average rank (AUC, F1) bar chart
    rk = pd.DataFrame({m: stats_out[m]["avg_rank"] for m in ["auc", "f1"]})
    rk = rk.sort_values("auc")
    fig, ax = plt.subplots(figsize=(3.5, 1.8))
    x = np.arange(len(rk))
    ax.bar(x - 0.2, rk["auc"], 0.4, label="AUC rank", color="#2b6cb0")
    ax.bar(x + 0.2, rk["f1"], 0.4, label="F1 rank", color="#a0aec0")
    ax.set_xticks(x, rk.index, fontsize=6.5)
    ax.set_ylabel("Mean rank (lower = better)")
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "avg_rank.pdf")
    fig.savefig(FIG / "avg_rank.png", dpi=200)
    plt.close(fig)
    print("done")


if __name__ == "__main__":
    main()
