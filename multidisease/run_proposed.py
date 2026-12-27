"""Proposed model: Heterogeneous Stacked Ensemble with MCC-optimised
decision Threshold (HSE-T), plus ablations and deeper analysis.

Uses exactly the same 3x10 repeated stratified CV splits as
run_experiments.py (same seed), so results are directly comparable.
Outputs go to results/proposed_*.csv / .json and paper/figures.
"""
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline

from run_experiments import DATASETS, OUT, FIG, SEED, models, preprocessor

warnings.filterwarnings("ignore")
BASE = ["LR", "SVM", "RF", "XGB", "LGBM"]          # level-0 learners
OTHERS = ["NB", "KNN", "DT", "MLP"]                # remaining baselines
GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)  # threshold search grid


def best_threshold(y, p):
    """Threshold on the grid that maximises MCC (ties -> closest to 0.5)."""
    scores = np.array([matthews_corrcoef(y, (p >= t).astype(int))
                       for t in GRID])
    cand = GRID[np.isclose(scores, scores.max())]
    return float(cand[np.argmin(np.abs(cand - 0.5))])


class HSET(BaseEstimator, ClassifierMixin):
    """Heterogeneous Stacked Ensemble with MCC-optimised Threshold.

    Stage 1: K-fold out-of-fold (OOF) probabilities from heterogeneous
             base learners (linear, kernel, bagging, two boosting models).
    Stage 2: logistic-regression meta-learner on the OOF probability matrix.
    Stage 3: decision threshold chosen on nested OOF meta-probabilities to
             maximise MCC (robust to class imbalance).
    """

    def __init__(self, cat=(), k=5, base=tuple(BASE), seed=SEED):
        self.cat, self.k, self.base, self.seed = cat, k, base, seed

    def _pipe(self, X, name):
        return Pipeline([("pre", preprocessor(X, list(self.cat))),
                         ("clf", clone(models()[name]))])

    def fit(self, X, y):
        y = np.asarray(y)
        skf = StratifiedKFold(self.k, shuffle=True, random_state=self.seed)
        Z = np.zeros((len(y), len(self.base)))
        for tr, va in skf.split(X, y):                       # Stage 1
            for j, name in enumerate(self.base):
                m = self._pipe(X, name).fit(X.iloc[tr], y[tr])
                Z[va, j] = m.predict_proba(X.iloc[va])[:, 1]
        self.Z_ = Z
        self.base_ = {n: self._pipe(X, n).fit(X, y) for n in self.base}
        self.meta_ = LogisticRegression(C=1.0, max_iter=1000)  # Stage 2
        self.meta_.fit(Z, y)
        pm = cross_val_predict(LogisticRegression(C=1.0, max_iter=1000), Z, y,
                               cv=StratifiedKFold(self.k, shuffle=True,
                                                  random_state=self.seed),
                               method="predict_proba")[:, 1]
        self.thr_ = best_threshold(y, pm)                    # Stage 3
        self.y_ = y
        self.classes_ = np.array([0, 1])
        return self

    def base_proba(self, X):
        return np.column_stack([self.base_[n].predict_proba(X)[:, 1]
                                for n in self.base])

    def predict_proba(self, X):
        p = self.meta_.predict_proba(self.base_proba(X))[:, 1]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.thr_).astype(int)


def metrics(yt, p, thr):
    yh = (p >= thr).astype(int)
    tn = ((yh == 0) & (yt == 0)).sum()
    fp = ((yh == 1) & (yt == 0)).sum()
    return dict(acc=accuracy_score(yt, yh),
                prec=precision_score(yt, yh, zero_division=0),
                rec=recall_score(yt, yh), spec=tn / max(tn + fp, 1),
                f1=f1_score(yt, yh), auc=roc_auc_score(yt, p),
                mcc=matthews_corrcoef(yt, yh), brier=brier_score_loss(yt, p))


def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    out, run, k = {}, 0, len(items)
    for i, (m, p) in enumerate(items):
        run = max(run, min(1, (k - i) * p))
        out[m] = run
    return out


def auc_scorer(est, X, y):
    return roc_auc_score(y, est.predict_proba(X)[:, 1])


def main():
    if "--analysis-only" in sys.argv:
        return analysis()
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=SEED)
    rows, times = [], []
    for dname, loader in DATASETS.items():
        X, y, cat = loader()
        y = y.to_numpy()
        t_ds = time.time()
        for k, (tr, te) in enumerate(cv.split(X, y)):
            Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
            # ---- proposed model (also yields base-learner predictions)
            t0 = time.time()
            h = HSET(cat=cat).fit(Xtr, ytr)
            t_fit = time.time() - t0
            B = h.base_proba(Xte)
            p_hse = h.predict_proba(Xte)[:, 1]
            times.append(dict(dataset=dname, model="HSE-T", fit_s=t_fit))
            add = lambda name, p, thr: rows.append(
                dict(dataset=dname, model=name, fold=k, thr=thr,
                     **metrics(yte, p, thr)))
            add("HSE-T", p_hse, h.thr_)
            # ---- ablations
            add("Stack@0.5", p_hse, 0.5)
            p_vote = B.mean(axis=1)
            add("Vote@0.5", p_vote, 0.5)
            add("Vote+T", p_vote, best_threshold(ytr, h.Z_.mean(axis=1)))
            j = BASE.index("LR")
            add("LR+T", B[:, j], best_threshold(ytr, h.Z_[:, j]))
            # ---- baselines at the default threshold
            for j, n in enumerate(BASE):
                add(n, B[:, j], 0.5)
            for n in OTHERS:
                t0 = time.time()
                m = h._pipe(X, n).fit(Xtr, ytr)
                times.append(dict(dataset=dname, model=n,
                                  fit_s=time.time() - t0))
                add(n, m.predict_proba(Xte)[:, 1], 0.5)
            for n in BASE:  # single-fit timing for base learners
                t0 = time.time()
                h._pipe(X, n).fit(Xtr, ytr)
                times.append(dict(dataset=dname, model=n,
                                  fit_s=time.time() - t0))
        r = pd.DataFrame([x for x in rows if x["dataset"] == dname])
        g = r.groupby("model")[["auc", "f1", "mcc"]].mean()
        print(f"\n== {dname} ({time.time()-t_ds:.0f}s)\n{g.round(3)}")

    folds = pd.DataFrame(rows)
    folds.to_csv(OUT / "proposed_fold_metrics.csv", index=False)
    mean = folds.groupby(["dataset", "model"]).mean(numeric_only=True)\
        .drop(columns="fold")
    mean.to_csv(OUT / "proposed_mean_metrics.csv")
    tdf = pd.DataFrame(times).groupby("model").fit_s.mean()
    tdf.to_csv(OUT / "fit_time.csv")

    # ---- statistics: HSE-T vs the nine baselines
    order = BASE[:1] + ["NB", "KNN", "DT"] + BASE[1:2] + ["MLP"] + BASE[2:]
    allm = order + ["HSE-T"]
    st = {}
    for metric in ["auc", "mcc", "f1", "acc"]:
        piv = folds.pivot_table(index=["dataset", "fold"], columns="model",
                                values=metric)[allm]
        chi, p = stats.friedmanchisquare(*[piv[m] for m in allm])
        rk = piv.rank(axis=1, ascending=False).mean().sort_values()
        raw = {m: float(stats.wilcoxon(piv["HSE-T"], piv[m]).pvalue)
               for m in order}
        st[metric] = dict(chi2=float(chi), p=float(p),
                          avg_rank=rk.round(2).to_dict(),
                          diff_vs=(piv["HSE-T"].mean() - piv[order].mean())
                          .round(4).to_dict(),
                          holm_vs_hse=holm(raw))
    json.dump(st, open(OUT / "proposed_stats.json", "w"), indent=2)
    print(json.dumps({k: v["avg_rank"] for k, v in st.items()}, indent=1))

    analysis()


def analysis():
    folds = pd.read_csv(OUT / "proposed_fold_metrics.csv")
    mean = folds.groupby(["dataset", "model"]).mean(numeric_only=True)
    # ---- interpretability: permutation importance of HSE-T (held-out 30%)
    imp_rows = []
    for dname, loader in DATASETS.items():
        X, y, cat = loader()
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
                                              stratify=y, random_state=SEED)
        h = HSET(cat=cat).fit(Xtr, ytr)
        pi = permutation_importance(h, Xte, yte, scoring=auc_scorer,
                                    n_repeats=10, random_state=SEED)
        for f, mu, sd in zip(X.columns, pi.importances_mean,
                             pi.importances_std):
            imp_rows.append(dict(dataset=dname, feature=f, imp=mu, sd=sd))
    imp = pd.DataFrame(imp_rows)
    imp.to_csv(OUT / "proposed_importance.csv", index=False)

    # ---- figure: sensitivity / specificity, baselines vs HSE-T
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    dnames = list(DATASETS.keys())
    show = ["LR", "SVM", "RF", "XGB", "HSE-T"]
    cols = ["#9ab", "#c9a", "#8b8", "#db8", "#2b6cb0"]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
    for ax, met, title in zip(axes, ["rec", "spec"],
                              ["Sensitivity", "Specificity"]):
        x = np.arange(len(dnames))
        for i, (m, c) in enumerate(zip(show, cols)):
            v = [mean.loc[(d, m), met] for d in dnames]
            ax.bar(x + (i - 2) * 0.16, v, 0.16, color=c, label=m)
        ax.set_xticks(x, ["Heart", "Diab.", "CKD", "Liver", "Breast"],
                      rotation=35)
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=5.5, ncol=5, frameon=False, loc="lower left",
                   bbox_to_anchor=(0.0, 1.13), columnspacing=0.8,
                   handlelength=1.2)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.25, top=0.78,
                        wspace=0.08)
    fig.savefig(FIG / "sens_spec.pdf")
    fig.savefig(FIG / "sens_spec.png", dpi=200)
    print("done")


if __name__ == "__main__":
    main()
