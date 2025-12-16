# Fairness-Aware Prediction on COMPAS (Race)

This project analyzes racial disparities in recidivism prediction using the COMPAS dataset and evaluates a simple fairness mitigation method (Kamiran & Calders reweighing).

## Problem
We train binary classifiers to predict whether a defendant will re-offend within two years (`two_year_recid`).  
We evaluate both overall predictive performance and group fairness across race:
- African-American
- Caucasian

## Dataset
Source: ProPublica COMPAS analysis (`compas-scores-two-years.csv`), saved locally as `data/compas.csv`.

### Filtering (ProPublica-style)
We filter rows using:
- `days_b_screening_arrest` in [-30, 30]
- `is_recid != -1`
- `c_charge_degree != 'O'`
- `score_text != 'N/A'`
- `race in {'African-American', 'Caucasian'}`

## Features / Target / Sensitive Attribute
**Features**
- age, priors_count, juv_fel_count, juv_misd_count, juv_other_count
- c_charge_degree, sex (one-hot encoded)

**Target**
- `two_year_recid` (0/1)

**Sensitive attribute (not used as a feature)**
- `race` (used only for fairness evaluation)

## Models
Baselines:
- Logistic Regression
- Random Forest

Fairness mitigation:
- **Reweighing** (pre-processing sample weighting computed on the training set only)

## Metrics
Overall:
- Accuracy
- ROC-AUC

Fairness (by race, threshold = 0.5):
- FPR (False Positive Rate)
- FNR (False Negative Rate)

We report group gaps as:
- `gap = metric(African-American) − metric(Caucasian)`

## Results (Test set, same train/test split)
Baseline models exhibit substantial racial disparities despite comparable overall accuracy.
Across both logistic regression and random forest classifiers, we observe markedly higher false positive rates (FPR) for African-American defendants and higher false negative rates (FNR) for Caucasian defendants, indicating asymmetric error allocation that is not visible from aggregate performance metrics alone.

Applying Kamiran and Calders reweighing substantially improves group fairness for logistic regression.
Specifically, the FPR gap between African-American and Caucasian defendants decreases from 0.159 to 0.102, representing an approximate 36% relative reduction, while ROC-AUC remains essentially unchanged (0.707 → 0.706). This suggests that a simple pre-processing intervention can meaningfully reduce disparate impact without sacrificing predictive performance.

In contrast, random forest models exhibit smaller fairness gains under reweighing. While the FPR gap is modestly reduced (0.125 → 0.111), overall performance remains largely unchanged. This difference highlights how model structure and inductive bias influence the effectiveness of fairness interventions, and that increased model complexity does not guarantee improved fairness outcomes.

Overall, these results demonstrate a key tradeoff in algorithmic decision-making: fairness disparities can persist even in reasonably accurate models, but targeted mitigation strategies can reduce inequities when applied with careful evaluation.
### Logistic Regression
- **Baseline:** Accuracy=0.649, AUC=0.707, FPR gap=0.159, FNR gap=-0.236  
- **Reweighing:** Accuracy=0.659, AUC=0.706, FPR gap=0.102, FNR gap=-0.235  

**Key takeaway:** Reweighing reduced the **FPR gap** from **0.159 → 0.102** (~36% reduction) with essentially unchanged AUC.

### Random Forest
- **Baseline:** Accuracy=0.634, AUC=0.668, FPR gap=0.125, FNR gap=-0.148  
- **Reweighing:** Accuracy=0.636, AUC=0.666, FPR gap=0.111, FNR gap=-0.157  

**Key takeaway:** Reweighing produced smaller improvements for Random Forest, suggesting mitigation effectiveness can depend on model choice.

## Figures
After running the notebook, figures are saved in `figures/`:
- `fpr_gap_by_model.png`
- `fnr_gap_by_model.png`
- `accuracy_by_model.png`
- `auc_by_model.png`

## How to Run
### 1) Install dependencies
```bash
pip install -r requirements.txt
