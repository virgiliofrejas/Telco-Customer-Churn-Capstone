
# Telco Customer Churn Prediction

**AIM Post Graduate Diploma in Artificial Intelligence and Machine Learning — Pillar 5 Capstone Project**

**Author:** Virgilio A. Frejas

## Project Overview

This project develops and evaluates supervised machine learning models to identify telecommunications customers at risk of churn.

The objective is to demonstrate an end-to-end machine learning workflow and examine how churn predictions could support proactive customer retention.

The project is an academic proof of concept, not a production-ready customer retention system.

## Dataset

**Dataset:** IBM Telco Customer Churn

**Source:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The dataset contains 7,043 customer records and 21 original columns, including the target variable `Churn`.

The target is encoded as:

- `0` — Customer retained
- `1` — Customer churned

The data contains approximately 26.54% churned customers.

### Download Instructions

1. Visit the Kaggle dataset URL above.
2. Download the dataset.
3. Extract the CSV file.
4. Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the project's `data/` directory.

The dataset CSV is excluded from GitHub through `.gitignore`. It must be downloaded separately to reproduce the notebook.

## Methodology

The project follows these stages:

1. **Problem framing:** Define customer churn as a binary classification problem and establish evaluation criteria.
2. **Data understanding:** Inspect the dataset, data types, quality, distributions, and target imbalance.
3. **Data preprocessing and EDA:** Apply stratified partitioning, handle blank TotalCharges values, examine churn relationships, and create engineered features.
4. **Feature preparation:** Apply one-hot encoding and numerical scaling. Evaluate ANOVA-based feature selection and Principal Component Analysis (PCA).
5. **Model development:** Train and compare Logistic Regression, Random Forest, and Gradient Boosting.
6. **Model optimization:** Conduct cross-validated hyperparameter tuning and validation-based threshold analysis.
7. **Final evaluation:** Evaluate the selected configuration on an independent test partition.
8. **Explainability and responsible AI:** Use permutation importance, SHAP, demographic fairness auditing, and model limitation assessment.

### Dataset Partitioning

| Partition | Records | Purpose |
|---|---:|---|
| Training | 4,930 | Model training and cross-validation |
| Validation | 1,056 | Model comparison and threshold selection |
| Test | 1,057 | Final independent evaluation |

A stratified random split preserves approximately the same churn prevalence across partitions.

## Selected Model

**Algorithm:** Gradient Boosting Classifier

**Selected configuration:**

- Estimators: 150
- Learning rate: 0.03
- Maximum tree depth: 4
- Minimum samples per leaf: 10
- Random state: 42
- Classification threshold: 0.30

The configuration was selected using training and validation results. The test dataset was reserved for final evaluation.

### Final Test Performance

| Metric | Result |
|---|---:|
| Accuracy | 0.7644 |
| Precision | 0.5440 |
| Recall | 0.7046 |
| F1-score | 0.6140 |
| ROC-AUC | 0.8364 |
| Average Precision | 0.6588 |

**Test confusion matrix:**

- True negatives: 610
- False positives: 166
- False negatives: 83
- True positives: 198

The model identified 198 of 281 actual churners in the test partition. Its recall of 70.46% was below the provisional 75% recall target used during validation-based model selection.

These results describe predictive classification performance, not demonstrated retention effectiveness.

## Explainability and Fairness

Permutation importance identified contract type and customer tenure as the strongest predictors by their contribution to model discrimination.

SHAP analysis provided global and individual explanations of how encoded customer characteristics contribute to model outputs.

A preliminary demographic audit identified differences in recall and false-positive rates across gender and senior-citizen groups. These observations warrant further investigation but do not establish discrimination or causation.

## Project Structure

```text
Telco-Customer-Churn-Capstone/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/
│   ├── churn_gradient_boosting_pipeline.joblib
│   └── churn_model_config.json
├── notebooks/
│   └── Virgilio_Frejas_Pillar_5_Capstone_Project.ipynb
├── reports/
├── src/
├── .gitignore
├── README.md
└── requirements.txt
```

The dataset is stored locally and is not committed to the repository.

## Environment and Installation

The project was developed using Python 3.11, Jupyter Notebook, and Visual Studio Code on macOS.

To reproduce the project:

1. Clone or download this repository.
2. Install Python 3.11 and create a virtual environment.
3. Activate the environment.
4. Install the dependencies using:

   `python -m pip install -r requirements.txt`

5. Download the dataset from Kaggle and place the CSV file in `data/`.
6. Open the notebook in Jupyter or VS Code.
7. Ensure the notebook's working directory is `notebooks/`.
8. Restart the Python kernel and execute all notebook cells in sequence.

The notebook loads the dataset using a relative path, `../data/`, and saves model artifacts to `../models/`.

The requirements file records the package versions used during development. Reproduction on another operating system may require compatible dependencies.

## Saved Model Artifacts

The `models/` directory contains:

- `churn_gradient_boosting_pipeline.joblib` — fitted preprocessing and classification pipeline.
- `churn_model_config.json` — classification threshold, hyperparameters, input features, and test metrics.

The notebook verifies that reloading the saved pipeline reproduces the original test predictions.

Serialized Python model artifacts should be loaded only from trusted sources.

## Limitations and Responsible Use

This project uses a static public dataset without a reliable chronological sequence for time-based evaluation.

The results do not establish future predictive performance, causal explanations for churn, or the effectiveness of any customer retention intervention.

Before deploying a similar model, an organization should conduct prospective validation, probability calibration assessment, intervention-cost analysis, fairness evaluation, and privacy review.

The model is intended as a decision-support prototype, with human oversight recommended for consequential business actions.

## Academic Context

Submitted as part of the AIM Post Graduate Diploma in Artificial Intelligence and Machine Learning, Pillar 5 Capstone Project.
