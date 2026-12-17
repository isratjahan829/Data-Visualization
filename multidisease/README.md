# Multi-Disease Detection: Comparative Analysis of ML Algorithms

Code, data and results for the IEEE conference paper in `../paper/main.pdf`.

## Datasets (`data/`)
| File | Disease | Original source |
|---|---|---|
| heart.csv | Heart disease | Cleveland data (Detrano et al., 1989), widely used 303-record copy |
| diabetes.csv | Diabetes | Pima Indians Diabetes (Smith et al., 1988) |
| ckd.csv | Chronic kidney disease | UCI CKD (Rubini et al., 2015) |
| liver.csv | Liver disease | UCI ILPD (Ramana & Venkateswarlu, 2012) |
| (built in) | Breast cancer | WDBC via `sklearn.datasets.load_breast_cancer` |

## Run
```bash
pip install scikit-learn xgboost lightgbm pandas matplotlib scipy
python multidisease/run_experiments.py   # ~2-3 min, writes results/ and paper/figures/
python multidisease/make_tables.py       # writes paper/tables/*.tex
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
Protocol: 9 classifiers (LR, NB, KNN, DT, SVM, MLP, RF, XGBoost, LightGBM),
3x10 repeated stratified CV, leakage-free preprocessing, Friedman + Holm-corrected Wilcoxon tests.
