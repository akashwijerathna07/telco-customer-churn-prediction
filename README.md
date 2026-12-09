# Telco Customer Churn Prediction

Binary classification to predict whether a telecom customer will churn, comparing K-Nearest Neighbours, Logistic Regression and Random Forest.

## Dataset
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample data): 7,043 customers, 21 attributes, 26.5% churn. Stored in `data/`.

## Project structure
```
data/        raw dataset
notebooks/   churn_analysis.ipynb (full analysis)
figures/     all charts used in the report
models/      saved models (generated, not committed)
results_*.csv  test and cross-validation metrics
```

## How to run
```bash
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```
Then open `notebooks/churn_analysis.ipynb` and run all cells (about 3 minutes).

## Approach
1. EDA: class balance, distributions, churn rate by category, chi-square / Cramér's V, PCA
2. Preprocessing: type fixes, structural zeros, merged redundant levels, 5 engineered features, scaling and one-hot encoding in pipelines
3. Experimental setting 1: baseline models with default hyperparameters
4. Experimental setting 2: GridSearchCV (stratified 5-fold) with class weights / SMOTE
5. Evaluation: F1 (churn class) as the primary metric, plus precision, recall, ROC-AUC and PR-AUC
6. Ethics: explainability (coefficients, feature and permutation importance) and fairness across gender and age

## Results (test set, tuned models)
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| KNN | 0.489 | 0.834 | 0.617 | 0.833 |
| Logistic Regression | 0.516 | 0.783 | 0.622 | 0.843 |
| **Random Forest** | 0.545 | 0.773 | **0.639** | **0.846** |

