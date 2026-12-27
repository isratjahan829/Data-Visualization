"""Publication-quality result figures (vector PDF + 300-dpi PNG).

Reads results/proposed_fold_metrics.csv (written by run_proposed.py) and
writes figures to paper/figures/. Colour-blind-safe Okabe-Ito palette,
STIX serif fonts to match IEEE Times typesetting.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
FIG = ROOT.parent / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300,
})
OKABE = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#D55E00"]
BLUE, DARK, GREY, LIGHT = "#0072B2", "#333333", "#9A9A9A", "#E9EEF5"

BASE = ["LR", "NB", "KNN", "DT", "SVM", "MLP", "RF", "XGB", "LGBM"]
ALL = BASE + ["HSE-T"]
DN = ["Heart (Cleveland)", "Diabetes (Pima)", "CKD", "Liver (ILPD)",
      "Breast cancer (WDBC)"]
SHORT = dict(zip(DN, ["Heart", "Diabetes", "CKD", "Liver", "Breast"]))
f = pd.read_csv(R / "proposed_fold_metrics.csv")


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def ci95(x):
    x = np.asarray(x)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), h


# ---------------------------------------------------------------- 1. forest
def forest(metric="mcc", label="MCC", name="fig_forest_mcc"):
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 2.35))
    for ax, d in zip(axes, DN):
        sub = f[f.dataset == d]
        res = {m: ci95(sub[sub.model == m][metric]) for m in ALL}
        order = sorted(BASE, key=lambda m: res[m][0]) + ["HSE-T"]
        best_base = max(BASE, key=lambda m: res[m][0])
        ax.axhspan(len(order) - 1.5, len(order) - 0.5, color=LIGHT, lw=0)
        ax.axvline(res[best_base][0], color=GREY, lw=0.6, ls=(0, (3, 2)))
        for i, m in enumerate(order):
            mu, h = res[m]
            c = BLUE if m == "HSE-T" else (DARK if m == best_base else GREY)
            ax.errorbar(mu, i, xerr=h, fmt="o", ms=3.2 if m == "HSE-T" else 2.6,
                        color=c, ecolor=c, elinewidth=0.9, capsize=1.6,
                        mfc=c if m in ("HSE-T", best_base) else "white",
                        mew=0.8)
        ax.set_yticks(range(len(order)), order)
        for t in ax.get_yticklabels():
            if t.get_text() == "HSE-T":
                t.set_fontweight("bold"); t.set_color(BLUE)
        ax.set_title(SHORT[d])
        ax.set_xlabel(label)
        ax.grid(axis="x", lw=0.3, color="#DDDDDD")
        ax.set_axisbelow(True)
        lo = min(res[m][0] - res[m][1] for m in ALL)
        ax.set_xlim(max(lo - 0.03, -0.1), min(
            max(res[m][0] + res[m][1] for m in ALL) + 0.02, 1.0))
        ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(wspace=0.55)
    save(fig, name)


# ---------------------------------------------------------------- 2. CD diagram
def cd_diagram(ax, ranks, cd, title):
    names = sorted(ranks, key=ranks.get)
    k = len(names)
    lo, hi = 1, k
    ax.set_xlim(lo - 0.3, hi + 0.3)
    ax.set_ylim(0.82 - 0.1 - 0.085 * ((k + 1) // 2) + 0.02, 1.12)
    ax.axis("off")
    y0 = 0.82
    ax.plot([lo, hi], [y0, y0], color=DARK, lw=0.8)
    for r in range(lo, hi + 1):
        ax.plot([r, r], [y0, y0 + 0.04], color=DARK, lw=0.7)
        ax.text(r, y0 + 0.07, str(r), ha="center", va="bottom", fontsize=6.5)
    # CD bar
    yc = y0 + 0.24
    ax.plot([hi - cd, hi], [yc, yc], color=DARK, lw=1)
    for x in (hi - cd, hi):
        ax.plot([x, x], [yc - 0.03, yc + 0.03], color=DARK, lw=0.8)
    ax.text(hi - cd - 0.1, yc, f"CD = {cd:.2f}", ha="right",
            va="center", fontsize=6.5)
    half = (k + 1) // 2
    for i, n in enumerate(names):
        r = ranks[n]
        left = i < half
        yy = y0 - 0.1 - 0.085 * (i if left else k - 1 - i)
        xx = lo - 0.15 if left else hi + 0.15
        c = BLUE if n == "HSE-T" else DARK
        ax.plot([r, r, xx], [y0, yy, yy], color=c, lw=0.7)
        ax.text(xx + (-0.08 if left else 0.08), yy,
                f"{n} ({r:.2f})" if left else f"({r:.2f}) {n}",
                ha="right" if left else "left", va="center", fontsize=6.5,
                color=c, fontweight="bold" if n == "HSE-T" else "normal")
    # cliques: groups whose rank range < cd
    rs = [ranks[n] for n in names]
    cliques = []
    for i in range(k):
        j = max(j for j in range(i, k) if rs[j] - rs[i] < cd)
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for c_i, (a, b) in enumerate(cliques):
        yy = y0 - 0.06 - 0.045 * c_i
        ax.plot([rs[a] - 0.03, rs[b] + 0.03], [yy, yy], color="#C0392B",
                lw=1.6, solid_capstyle="round")
    ax.text(lo - 0.3, yc, title, ha="left", va="center", fontsize=8,
            fontweight="bold")


def cd_figure():
    k, nblk = len(ALL), f.groupby(["dataset", "fold"]).ngroups
    q = 3.164  # Studentized range / sqrt(2), alpha=0.05, k=10 (Demsar 2006)
    cd = q * np.sqrt(k * (k + 1) / (6 * nblk))
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.6))
    for ax, met, lab in zip(axes, ["auc", "mcc"], ["(a) AUC", "(b) MCC"]):
        piv = f.pivot_table(index=["dataset", "fold"], columns="model",
                            values=met)[ALL]
        rk = piv.rank(axis=1, ascending=False).mean().to_dict()
        cd_diagram(ax, rk, cd, lab)
    fig.subplots_adjust(hspace=0.12)
    save(fig, "fig_cd")
    return cd


# ---------------------------------------------------------------- 3. trade-off
def tradeoff():
    m = f.groupby(["dataset", "model"])[["rec", "spec", "mcc"]].mean()
    fig, ax = plt.subplots(figsize=(3.5, 2.75))
    # iso-Youden guide lines
    for j in (0.2, 0.4, 0.6, 0.8):
        xs = np.linspace(0, 1, 50)
        ax.plot(xs, xs + j, color="#EEEEEE", lw=0.6, zorder=0)
        ax.text(0.02, 0.02 + j + 0.01, f"J={j:.1f}", color="#BBBBBB",
                fontsize=5.5, rotation=36, va="bottom")
    markers = ["o", "s", "^", "D", "P"]
    for d, c, mk in zip(DN, OKABE, markers):
        for b in BASE:
            ax.scatter(1 - m.loc[(d, b), "spec"], m.loc[(d, b), "rec"],
                       s=7, color=c, alpha=0.35, marker=mk, lw=0)
        x0, y0 = 1 - m.loc[(d, "LR"), "spec"], m.loc[(d, "LR"), "rec"]
        x1, y1 = 1 - m.loc[(d, "HSE-T"), "spec"], m.loc[(d, "HSE-T"), "rec"]
        ax.annotate("", (x1, y1), (x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9,
                                    shrinkA=2, shrinkB=2, mutation_scale=7))
        ax.scatter(x0, y0, s=22, facecolor="white", edgecolor=c,
                   marker=mk, lw=0.9, zorder=3)
        ax.scatter(x1, y1, s=26, color=c, marker=mk, edgecolor="black",
                   lw=0.4, zorder=4, label=SHORT[d])
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls=":")
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(0.3, 1.02)
    ax.set_xlabel("1 $-$ specificity (false-positive rate)")
    ax.set_ylabel("Sensitivity (true-positive rate)")
    h, l = ax.get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], marker="o", ls="", mfc="white", mec=DARK, ms=4),
          Line2D([], [], marker="o", ls="", color=DARK, ms=4),
          Line2D([], [], marker="o", ls="", color=GREY, alpha=0.4, ms=3)]
    l += ["LR ($\\tau$=0.5)", "HSE-T ($\\tau^{*}$)", "other baselines"]
    ax.legend(h, l, loc="lower right", frameon=False, ncol=2,
              handletextpad=0.3, columnspacing=0.8)
    save(fig, "fig_tradeoff")


# ---------------------------------------------------------------- 4. paired gains
def paired_gain():
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.1), sharey=True)
    rng = np.random.default_rng(0)
    for ax, met, lab in zip(axes, ["auc", "mcc"],
                            ["$\\Delta$AUC (HSE-T $-$ LR)",
                             "$\\Delta$MCC (HSE-T $-$ LR)"]):
        data = []
        for d in DN:
            s = f[f.dataset == d].pivot(index="fold", columns="model",
                                        values=met)
            data.append((s["HSE-T"] - s["LR"]).to_numpy())
        ax.axvline(0, color=GREY, lw=0.6)
        for i, (d, x, c) in enumerate(zip(DN, data, OKABE)):
            bp = ax.boxplot(x, positions=[i], orientation="horizontal", widths=0.55,
                            showfliers=False, patch_artist=True,
                            medianprops=dict(color="black", lw=0.8),
                            boxprops=dict(facecolor=c + "55", edgecolor=c,
                                          lw=0.7),
                            whiskerprops=dict(color=c, lw=0.7),
                            capprops=dict(color=c, lw=0.7))
            ax.scatter(x, i + rng.uniform(-0.18, 0.18, len(x)), s=3,
                       color=c, alpha=0.7, lw=0, zorder=3)
        ax.set_yticks(range(len(DN)), [SHORT[d] for d in DN])
        ax.invert_yaxis()
        ax.set_xlabel(lab)
        ax.grid(axis="x", lw=0.3, color="#DDDDDD")
        ax.set_axisbelow(True)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig_paired_gain")


# ---------------------------------------------------------------- 5. ablation
def ablation():
    var = ["LR", "LR+T", "Vote@0.5", "Vote+T", "Stack@0.5", "HSE-T"]
    lab = ["LR", "LR + $\\tau^{*}$", "Vote", "Vote + $\\tau^{*}$", "Stack",
           "HSE-T"]
    m = f.groupby(["dataset", "model"])["mcc"].mean()
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    x = np.arange(len(var))
    for d, c in zip(DN, OKABE):
        y = [m.loc[(d, v)] for v in var]
        ax.plot(x, y, color=c, lw=0.9, marker="o", ms=3, label=SHORT[d])
    avg = [f[f.model == v].mcc.mean() for v in var]
    ax.plot(x, avg, color="black", lw=1.6, ls=(0, (4, 1.5)), marker="s",
            ms=3.5, label="Mean")
    for xi, a in zip(x, avg):
        ax.text(xi + 0.12, a - 0.045, f"{a:.3f}", ha="left", va="top",
                fontsize=6, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none",
                          alpha=0.9))
    ax.axvspan(4.6, 5.4, color=LIGHT, lw=0, zorder=0)
    ax.set_xticks(x, lab)
    ax.set_ylabel("MCC")
    ax.set_ylim(0.15, 1.02)
    ax.grid(axis="y", lw=0.3, color="#DDDDDD")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), columnspacing=1.0,
              handlelength=1.6)
    save(fig, "fig_ablation")


# ---------------------------------------------------------------- 6. heatmap
def rank_heatmap():
    mets = [("acc", "Acc"), ("f1", "F1"), ("auc", "AUC"), ("mcc", "MCC")]
    m = f.groupby(["dataset", "model"])[[k for k, _ in mets]].mean()
    cols, vals, rk = [], [], []
    for d in DN:
        for k, lab in mets:
            v = m.loc[d][k].reindex(ALL)
            cols.append(f"{lab}")
            vals.append(v.to_numpy())
            rk.append(v.rank(ascending=False).to_numpy())
    V, RK = np.array(vals).T, np.array(rk).T
    fig, ax = plt.subplots(figsize=(7.16, 2.3))
    im = ax.imshow(RK, cmap="Blues_r", vmin=1, vmax=10, aspect="auto")
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            ax.text(j, i, f"{V[i, j]:.3f}"[1:] if V[i, j] < 1 else "1.00",
                    ha="center", va="center", fontsize=5.6,
                    color="white" if RK[i, j] <= 3.5 else "black",
                    fontweight="bold" if RK[i, j] == 1 else "normal")
    ax.set_yticks(range(len(ALL)), ALL)
    ax.set_xticks(range(len(cols)), cols)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for b in range(1, 5):
        ax.axvline(b * 4 - 0.5, color="white", lw=2.5)
    ax.axhline(8.5, color="white", lw=2)
    for i, d in enumerate(DN):
        ax.text(i * 4 + 1.5, -0.95, d, ha="center", va="bottom",
                fontsize=7.2, fontweight="bold")
    t = ax.get_yticklabels()[-1]
    t.set_fontweight("bold"); t.set_color(BLUE)
    cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.01)
    cb.set_label("Rank within dataset & metric", fontsize=6.5)
    cb.ax.invert_yaxis()
    cb.set_ticks([1, 4, 7, 10])
    cb.outline.set_linewidth(0.4)
    save(fig, "fig_rank_heatmap")


if __name__ == "__main__":
    forest()
    cd = cd_figure()
    tradeoff()
    paired_gain()
    ablation()
    rank_heatmap()
    print(f"CD = {cd:.3f}")
