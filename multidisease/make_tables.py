"""Turn results/*.csv into LaTeX tables for the paper."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
T = ROOT.parent / "paper" / "tables"
T.mkdir(parents=True, exist_ok=True)
order = ["LR", "NB", "KNN", "DT", "SVM", "MLP", "RF", "XGB", "LGBM"]
dnames = ["Heart (Cleveland)", "Diabetes (Pima)", "CKD", "Liver (ILPD)",
          "Breast cancer (WDBC)"]
short = ["Heart", "Diabetes", "CKD", "Liver", "Breast"]
m = pd.read_csv(R / "mean_metrics.csv").set_index(["dataset", "model"])
s = pd.read_csv(R / "std_metrics.csv").set_index(["dataset", "model"])

def fmt(v, best):
    t = f"{v:.3f}"[1:] if v < 1 else "1.00"
    return r"\textbf{" + t + "}" if best else t

# main results table: F1 / AUC / MCC per dataset
metrics = ["acc", "f1", "auc", "mcc"]
lines = []
for mdl in order:
    cells = [mdl]
    for d in dnames:
        for k in metrics:
            col = m.loc[d, k]
            cells.append(fmt(m.loc[(d, mdl), k], abs(m.loc[(d, mdl), k] - col.max()) < 5e-4))
    lines.append(" & ".join(cells) + r" \\")
(T / "main.tex").write_text("\n".join(lines) + "\n")

# std of AUC row (mean over models) for caption info
auc_sd = s["auc"].groupby(level=0).mean()
print(auc_sd.round(3))

# rank table
st = json.load(open(R / "stats.json"))
w = st["wilcoxon_auc_vs_best"]
rows = []
for mdl in sorted(order, key=lambda x: st["auc"]["avg_rank"][x]):
    mean_auc = m.xs(mdl, level="model")["auc"].mean()
    mean_f1 = m.xs(mdl, level="model")["f1"].mean()
    mean_mcc = m.xs(mdl, level="model")["mcc"].mean()
    p = "--" if mdl == w["best"] else (
        f"{w['holm'][mdl]:.1e}".replace("e-0", "e-").replace("e-", r"$\times10^{-") + "}$"
        if w["holm"][mdl] < 0.001 else f"{w['holm'][mdl]:.3f}")
    rows.append(f"{mdl} & {st['auc']['avg_rank'][mdl]:.2f} & {st['f1']['avg_rank'][mdl]:.2f} & "
                f"{mean_auc:.3f} & {mean_f1:.3f} & {mean_mcc:.3f} & {p} \\\\")
(T / "ranks.tex").write_text("\n".join(rows) + "\n")
print((T / "ranks.tex").read_text())
