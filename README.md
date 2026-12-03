# Credit Default Risk: An Interpretable Machine-Learning Case Study

This project evaluates whether financial-behaviour variables can help identify next-month credit-card default risk using public historical data.

> **Scope:** This is a research and educational case study based on public historical data. It does not support real lending decisions.

## Research Question

Can repayment history, credit limit, bill amounts, and previous payments help identify customers with elevated next-month default risk?

## Data

- **Source:** [UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients)
- **Observations:** 30,000 historical credit-card client records
- **Original input variables:** 23
- **Target:** Default payment in the next month
- **Context:** Historical credit-card data from Taiwan; this is not a current French bank portfolio or data from any specific lender.
- **Access:** The dataset is retrieved in the notebook with `ucimlrepo`; raw data are not versioned in this repository.
- **Missing values identified:** 0
- **Exact duplicate rows identified:** 35
- **Dataset citation:** Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C55S3H](https://doi.org/10.24432/C55S3H).
- **Dataset licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

These 35 rows repeat the same values across all 23 input variables and the target. They are retained; each source record has a unique client ID, and IDs are excluded from the model features.

**Split-integrity check:** All 30,000 source records have unique client IDs, and no IDs are shared across the training, validation, and test sets. Some identical feature profiles appear in more than one set because the core model excludes direct demographic variables. These are matching model inputs from different client IDs, not client-level overlap. The random split therefore evaluates held-out clients from the same historical population, including familiar financial-profile patterns.

Default rates for rare repayment-status categories should be interpreted cautiously because some groups contain very few observations.

## Model Design

The primary models use financial-behaviour variables only: credit limit, repayment history, bill amounts, and previous payments.

Direct demographic variables (`sex`, `education_level`, `marital_status`, and `age`) are excluded from the core model to keep the primary analysis focused on financial behaviour and to avoid the direct use of demographic attributes.

This exclusion should not be interpreted as a complete fairness assessment; indirect or proxy relationships may still remain in the retained features.

## Methodology

1. Loaded and documented the public dataset.
2. Checked data quality, class balance, repeated records, and recent repayment-status patterns.
3. Excluded direct demographic variables from the primary models.
4. Split the data into stratified training, validation, and final test sets:
   - Training: 60%
   - Validation: 20%
   - Test: 20%
   - Random seed: 42
5. Trained:
   - Logistic Regression as an interpretable baseline
   - Random Forest as a non-linear comparison model
6. Compared both models on the validation set using ROC-AUC, Average Precision (AP), accuracy, precision, recall, and F1 score.
7. Compared decision thresholds of 20%, 30%, 40%, 50%, and 60% on the validation set.
8. Selected the tested threshold with the highest validation F1 score.
9. Fixed the selected Random Forest model and decision threshold.
10. Evaluated them once on the untouched final test set.
11. Examined calibration and Random Forest feature importance for model interpretation.

## Validation Results

| Model | ROC-AUC | Average Precision (AP) | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (50% threshold) | 0.719 | 0.495 | 0.812 | 0.725 | 0.244 | 0.365 |
| Random Forest (50% threshold) | 0.784 | 0.551 | 0.818 | 0.675 | 0.345 | 0.457 |

Random Forest was selected as the stronger comparison model based on validation-set performance.

## Validation Threshold Selection

Among the tested thresholds, **30%** achieved the highest validation F1 score.

| Metric at selected threshold | Result |
|---|---:|
| Selected threshold | 30% |
| Customers flagged for review | 1,289 |
| Share of validation set flagged | 21.5% |
| Defaults captured | 709 of 1,327 |
| Precision | 55.0% |
| Recall | 53.4% |
| F1 score | 0.542 |

Threshold selection is illustrative. A real operating threshold would depend on review capacity and the relative costs of missed defaults and false alerts.

## Final Test Results

The selected Random Forest model and validation-selected threshold were evaluated once on the untouched test set.

| Metric | Result |
|---|---:|
| Selected threshold | 30% |
| ROC-AUC | 0.777 |
| Average Precision (AP) | 0.553 |
| Accuracy | 0.802 |
| Precision | 0.554 |
| Recall | 0.534 |
| F1 score | 0.544 |
| Customers flagged for review | 1,279 |
| Share of test set flagged | 21.3% |
| Defaults captured | 709 of 1,327 |

## Key Findings

- On the validation set, Random Forest achieved ROC-AUC **0.784** and Average Precision (AP) **0.551**, compared with **0.719** and **0.495** for Logistic Regression.
- The selected validation threshold was **30%**, which achieved the highest F1 score (**0.542**) among the tested thresholds.
- At this validation threshold, **1,289 of 6,000** customers (**21.5%**) were flagged for review, capturing **709 of 1,327** defaults.
- On the untouched test set, Random Forest achieved ROC-AUC **0.777**, Average Precision (AP) **0.553**, accuracy **0.802**, precision **0.554**, recall **0.534**, and F1 score **0.544**.
- On the final test set, **1,279 of 6,000** customers (**21.3%**) were flagged for review, capturing **709 of 1,327** defaults.
- The strongest Random Forest features were `repayment_status_sep` and `repayment_status_aug`.

## Visualisations

### Default Rate by Recent Repayment Status

![Default rate by recent repayment status](figures/default_rate_by_recent_repayment_status.png)

### Model Comparison on the Validation Set

![ROC and Precision–Recall model comparison](figures/model_comparison_curves.png)

### Validation Threshold Trade-Off

![Threshold trade-off](figures/threshold_tradeoff.png)

### Random Forest Feature Importance

![Random Forest feature importance](figures/random_forest_feature_importance.png)

Additional diagnostic figures are available in the `figures/` folder, including:

- Logistic Regression ROC and Precision–Recall curves
- Validation calibration diagnostic
- Validation confusion matrix at the selected threshold
- Final test-set confusion matrix

## Reproducible Outputs

The `data/processed/` directory contains:

- `model_comparison_metrics.csv` — validation model-comparison results
- `threshold_analysis.csv` — validation threshold analysis
- `random_forest_feature_importance.csv` — Random Forest feature importance
- `final_test_metrics.csv` — final held-out test metrics

## Project Structure

```text
credit-default-risk-scoring/
├── credit-default-risk-scoring.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── processed/
│       ├── model_comparison_metrics.csv
│       ├── threshold_analysis.csv
│       ├── random_forest_feature_importance.csv
│       └── final_test_metrics.csv
└── figures/
```

## Reproducibility

Install the project dependencies:

```bash
pip install -r requirements.txt
```

Then launch the notebook:

```bash
jupyter notebook credit-default-risk-scoring.ipynb
```

An internet connection is required the first time the notebook retrieves the public dataset.

## Limitations

- The dataset contains historical credit-card data from Taiwan and does not represent a current French bank portfolio or any specific lender.
- The decision threshold was selected on the validation set by maximising F1 score among the tested thresholds; a production threshold would depend on review capacity and the relative cost of missed defaults versus false alerts.
- Final performance is reported on one held-out test split. Additional cross-validation and out-of-time validation would be required before any real-world deployment.
- Model scores should not be interpreted as production-ready probabilities of default without further validation and calibration.
- Feature importance reflects model associations, not causal drivers of default.
- The core model excludes direct demographic variables, but this is not a substitute for a complete fairness assessment.

## Skills Demonstrated

- Python and Jupyter Notebook
- `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn`
- Data-quality checks and exploratory credit-risk analysis
- Logistic Regression and Random Forest classification
- Stratified train/validation/test splitting
- ROC-AUC and Average Precision (AP)
- Precision, recall, F1 score, and confusion-matrix analysis
- Decision-threshold analysis
- Calibration diagnostics
- Random Forest feature-importance analysis
- Reproducible outputs and GitHub-ready project documentation
