# Diabetes Risk Prediction Using Machine Learning

## Overview
Early identification of diabetes risk enables preventive intervention and reduces long-term healthcare costs.  
This project implements an end-to-end machine learning pipeline to predict diabetes outcomes using patient demographic, clinical, and lifestyle data.

The project emphasizes **model evaluation beyond a single metric**, focusing on interpretability, robustness, and decision-aware model selection.

---

## Dataset
The dataset contains patient-level health information including:

- Demographics: Age, Gender
- Clinical metrics: Glucose, Blood Pressure, BMI, Cholesterol
- Lifestyle factors: Smoking, Alcohol, Physical activity
- Medical history: Family history, Hypertension

**Target variable**
- `Outcome`  
  - 0: Non-diabetic  
  - 1: Diabetic  

The dataset exhibits **class imbalance**, with fewer diabetic cases.

---

## Project Structure
workspace/
│
├── data/
│ └── Diabetes_Dataset.csv
├── model/
│ └── diabetes_model_pipeline.joblib
├── src/
│ ├── preprocessing.py # Feature preprocessing
│ ├── model.py # Model definitions
│ ├── train.py # Training pipeline
│ └── evaluate.py # Evaluation & visualization
├── main.py # Entry point
├── requirements.txt
└── README.md


---

## Methodology

### 1. Data Preprocessing
- Missing values imputed using:
  - Median (numerical features)
  - Mode (categorical features)
- Numerical features scaled with `StandardScaler`
- Categorical features encoded using `OneHotEncoder`
- Implemented using `ColumnTransformer` for reproducibility

---

### 2. Handling Class Imbalance
The target variable is imbalanced.

To address this:
- **SMOTE (Synthetic Minority Oversampling Technique)** is applied
- Resampling is performed **only on the training set**
- Class distributions before and after SMOTE are logged

This approach improves minority-class learning while preventing data leakage.

---

### 3. Models Evaluated
The following classifiers were trained and evaluated under identical preprocessing and resampling conditions:

- Logistic Regression
- Random Forest
- XGBoost (final model)

---

## Evaluation Strategy

Because the dataset is imbalanced, multiple complementary metrics and plots are used:

- **ROC-AUC** – Overall ranking performance
- **Precision–Recall curves** – Minority-class detection quality
- **Calibration curves** – Reliability of predicted probabilities

Relying on ROC-AUC alone is insufficient for informed model selection in imbalanced settings.

---

## Results and Interpretation

### ROC Curve Analysis
Logistic Regression and XGBoost achieved **similar ROC-AUC scores**, indicating comparable ranking ability.

This suggests that the dominant signal in the data is largely linear.

---

### Precision–Recall Curve Analysis
Precision–Recall curves revealed differences not visible in ROC analysis:

- XGBoost maintained higher recall at comparable precision levels
- Logistic Regression showed faster precision degradation at higher recall

This makes XGBoost more suitable for recall-sensitive applications such as medical screening.

---

### Calibration Analysis
Calibration (reliability) plots showed:

- Logistic Regression produced better-calibrated probabilities
- XGBoost tended to be overconfident in certain probability ranges

This highlights a trade-off between **probability reliability** and **minority-class detection**.

---

## Model Selection Rationale

Although Logistic Regression performed competitively and offers strong interpretability and calibration, XGBoost was selected as the final model due to:

- Better performance on recall-focused metrics
- Ability to capture non-linear feature interactions
- Stronger minority-class detection

In settings where explainability or probability calibration is prioritized, Logistic Regression remains a viable alternative.

---

## Visual Diagnostics

The evaluation pipeline generates the following visualizations:

- ROC curve comparison across all models
- Precision–Recall curve comparison
- Calibration (reliability) curves
- Confusion matrix for the final model
- Feature importance plot for interpretability

These diagnostics provide a comprehensive view of model behavior and support informed decision-making.

---

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
