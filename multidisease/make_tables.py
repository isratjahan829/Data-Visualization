"""Turn results/*.csv into LaTeX tables for the paper."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
T = ROOT.parent / "paper" / "tables"
T.mkdir(parents=True, exist_ok=True)
base = ["LR", "NB", "KNN", "DT", "SVM", "MLP", "RF", "XGB", "LGBM"]
order = base + ["HSE-T"]
dnames = ["Heart (Cleveland)", "Diabetes (Pima)", "CKD", "Liver (ILPD)",
          "Breast cancer (WDBC)"]
m = pd.read_csv(R / "proposed_mean_metrics.csv").set_index(["dataset", "model"])
m = m.loc[(slice(None), order + ["LR+T", "Vote@0.5", "Vote+T", "Stack@0.5"]), :]


def f3(v):
    return f"{v:.3f}"[1:] if v < 1 else "1.00"


def bold(t, b):
    return r"\textbf{" + t + "}" if b else t


# ---- Table: per-dataset results, 9 baselines + HSE-T
lines = []
for mdl in order:
    cells = [r"\textbf{HSE-T (ours)}" if mdl == "HSE-T" else mdl]
    for d in dnames:
        for k in ["acc", "f1", "auc", "mcc"]:
            col = m.loc[d].loc[order, k]
            v = m.loc[(d, mdl), k]
            cells.append(bold(f3(v), abs(v - col.max()) < 5e-4))
    if mdl == "HSE-T":
        lines.append(r"\midrule")
    lines.append(" & ".join(cells) + r" \\")
(T / "main.tex").write_text("\n".join(lines) + "\n")

# ---- Table: overall ranks and significance vs HSE-T
st = json.load(open(R / "proposed_stats.json"))
avg = m.groupby(level="model").mean()


def pfmt(p):
    if p < 1e-3:
        e = f"{p:.0e}"
        mant, ex = e.split("e")
        return rf"${mant}{{\times}}10^{{{int(ex)}}}$" if p > 0 else "$<10^{-300}$"
    return f"{p:.3f}" if p < 1 else "1.000"


rows = []
for mdl in sorted(order, key=lambda x: st["auc"]["avg_rank"][x]):
    pa = "--" if mdl == "HSE-T" else pfmt(st["auc"]["holm_vs_hse"][mdl])
    pm = "--" if mdl == "HSE-T" else pfmt(st["mcc"]["holm_vs_hse"][mdl])
    name = r"\textbf{HSE-T}" if mdl == "HSE-T" else mdl
    a = avg.loc[mdl]
    rows.append(f"{name} & {st['auc']['avg_rank'][mdl]:.2f} & "
                f"{st['mcc']['avg_rank'][mdl]:.2f} & {a.auc:.3f} & "
                f"{a.mcc:.3f} & {a.rec:.3f} & {a.spec:.3f} & {a.brier:.3f} & "
                f"{pa} & {pm} \\\\")
(T / "ranks.tex").write_text("\n".join(rows) + "\n")

# ---- Table: ablation
abl = [("LR", "LR, $\\tau=0.5$ (best baseline)"),
       ("LR+T", "LR + MCC threshold"),
       ("Vote@0.5", "Soft vote of 5 learners, $\\tau=0.5$"),
       ("Vote+T", "Soft vote + MCC threshold"),
       ("Stack@0.5", "Stacking (meta-LR), $\\tau=0.5$"),
       ("HSE-T", "\\textbf{HSE-T} (stacking + MCC threshold)")]
cols = ["auc", "f1", "mcc", "rec", "spec", "brier"]
best = {c: (avg.loc[[a for a, _ in abl], c].min() if c == "brier"
            else avg.loc[[a for a, _ in abl], c].max()) for c in cols}
rows = []
for key, label in abl:
    cells = [label] + [bold(f"{avg.loc[key, c]:.3f}",
                            abs(avg.loc[key, c] - best[c]) < 5e-4)
                       for c in cols]
    rows.append(" & ".join(cells) + r" \\")
(T / "ablation.tex").write_text("\n".join(rows) + "\n")

# ---- Table: permutation importance (top-3 per dataset)
imp = pd.read_csv(R / "proposed_importance.csv")
pretty = {"ca": "no. major vessels (ca)", "thal": "thallium scan (thal)",
          "sex": "sex", "cp": "chest-pain type", "oldpeak": "ST depression",
          "Glucose": "plasma glucose", "BMI": "BMI", "Pregnancies": "pregnancies",
          "Age": "age", "DPF": "pedigree function",
          "sg": "specific gravity", "bu": "blood urea", "hemo": "haemoglobin",
          "sc": "serum creatinine", "al": "albumin", "pcv": "packed cell vol.",
          "Direct_Bilirubin": "direct bilirubin",
          "Alamine_Aminotransferase": "ALT", "Total_Bilirubin": "total bilirubin",
          "Aspartate_Aminotransferase": "AST",
          "Alkaline_Phosphotase": "alk. phosphatase"}
short = dict(zip(dnames, ["Heart", "Diabetes", "CKD", "Liver", "Breast"]))
rows = []
for d in dnames:
    top = imp[imp.dataset == d].sort_values("imp", ascending=False).head(3)
    txt = ", ".join(f"{pretty.get(r.feature, r.feature)} ({r.imp:.3f})"
                    for r in top.itertuples())
    rows.append(f"{short[d]} & {txt} \\\\")
(T / "importance.tex").write_text("\n".join(rows) + "\n")
for f in ["ranks", "ablation", "importance"]:
    print((T / f"{f}.tex").read_text())
