# Explainable cardiovascular risk prediction: GA + XGBoost + SHAP + ANFIS

Code accompanying the manuscript *"Genetic-algorithm parsimony reduces explanation stability without improving accuracy in cardiovascular risk prediction across three cohorts"*.

The pipeline combines genetic-algorithm (GA) feature selection, XGBoost, exact TreeSHAP attribution and a first-order Sugeno ANFIS (implemented in NumPy), and is evaluated with **nested, repeated cross-validation** on three public cohorts: heart failure (n=299), UCI heart disease (n=920, four hospitals) and Framingham (n=4,238). All data-dependent steps (imputation, scaling, GA selection, model fitting, stacking) are confined to the training folds.

## Key results (test performance, mean over repeated CV)

| Cohort | Hybrid accuracy (%) | Hybrid AUC | Majority-class accuracy (%) |
|---|---|---|---|
| Heart failure | 73.7 | 0.751 | 67.9 |
| UCI heart disease | 77.9 | 0.856 | 55.3 |
| Framingham | 84.8 | 0.703 | 84.8 |

The combined pipeline did **not** outperform plain XGBoost; see the paper and `results/Supplementary_Table_S1_full_metrics.csv`.

**Stability (exploratory, 30 bootstrap resamples per cohort):** GA-selected models (about 5 variables) had less stable SHAP rankings (Kendall's τ 0.45-0.58) than models using all variables (0.66-0.77); see `results/stability.json`.

## Repository layout

```
src/config.py     paths
src/lib.py        data loading, preprocessing, ANFIS, genetic algorithm
src/run.py        nested CV and leave-one-hospital-out experiments (resumable)
src/analyze.py    metrics, bootstrap CIs, paired comparisons
src/stability.py  bootstrap resampling for explanation/subset stability
src/stability_analyze.py  stability metrics (Kendall's tau, Jaccard, Nogueira)
src/paired_tests.py, paired_holm.py  paired bootstrap tests with Holm correction
src/figs.py       SHAP explanations, ANFIS rules, figures 1-5 (600 dpi PNG + PDF)
tests/            unit tests
results/          summary.json, expl.json, out-of-fold predictions, figures
data/             put the downloaded datasets here (see data/README.md)
run_all.sh        reproduces everything
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download the data as described in data/README.md
pytest -q tests
bash run_all.sh
```

Tested with Python 3.12, XGBoost 3.4, scikit-learn 1.9, SciPy 1.18, NumPy 2.5, pandas 3.0. `run.py` saves one file per outer fold and can be re-run to resume. Set `BUDGET=<seconds>` to stop after a time limit, and `REPS_HF`, `REPS_UCI`, `REPS_FRAM` to change the number of repetitions used by `analyze.py` (they must match the `run.py` argument).

## Method summary

- **GA:** binary chromosomes, fitness = 0.9·AUC(inner 3-fold CV) + 0.1·(1 − N_selected/m); population 16, 8 generations, crossover 0.8, mutation 1/m, elitism 2.
- **XGBoost:** 100 trees, depth 3, learning rate 0.1, subsampling 0.8, no tuning.
- **ANFIS:** top-4 variables by XGBoost gain, two Gaussian membership functions per input, ridge least squares for consequents, L-BFGS-B for membership parameters.
- **Hybrid:** logistic-regression stacker on out-of-fold XGBoost and ANFIS probabilities.
- **Baselines:** logistic regression, SVM, random forest, gradient boosting.

## Notes and limitations

The heart failure `time` variable is excluded because it is recorded after the outcome. None of the cohorts is post-surgical. See the paper for limitations.

## Licence and citation

MIT licence (see `LICENSE`). Please cite the associated article (see `CITATION.cff`). Datasets remain subject to their own licences.
