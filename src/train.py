# src/train.py

from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from collections import Counter

from src.preprocessing import build_preprocessor
from src.model import get_models

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "Diabetes_Dataset.csv"
MODEL_PATH = ROOT_DIR / "model" / "diabetes_model_pipeline.joblib"


def load_and_clean_data(path):
    data_file = pd.read_csv(path)
    print("Rows, Columns:", data_file.shape)
    print(data_file.head())

    data_file["Outcome"] = data_file["Outcome"].str.lower().str.strip().map({
        "diabetic": 1,
        "non-diabetic": 0,
        "non diabetic": 0
    })

    yes_no_columns = ["Family History", "Hypertension"]
    for col in yes_no_columns:
        data_file[col] = data_file[col].str.lower().str.strip().map({
            "yes": 1, "no": 0})

    data_file = data_file.rename(columns={"Diabetes Pedigree Function": "DPF"})
    return data_file


def train_pipeline():
    data_file = load_and_clean_data(DATA_PATH)

    numeric_features = [
        "Age", "Glucose", "Blood Pressure", "Skin Thickness",
        "Insulin", "BMI", "Cholesterol", "DPF"
    ]

    categorical_features = [
        "Gender", "Physical Activity", "Smoking",
        "Alcohol", "Family History", "Hypertension"
    ]

    X = data_file[numeric_features + categorical_features]
    Y = data_file["Outcome"]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, stratify=Y, test_size=0.2, random_state=42)

    # Class imbalance diagnostics
    print("\nClass distribution BEFORE SMOTE (training set):")
    print(Counter(Y_train))
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    models = get_models()

    # Temporary SMOTE application for diagnostics ONLY
    X_train_processed = preprocessor.fit_transform(X_train)
    smote = SMOTE(random_state=42)
    # fit_resample may return 2 or 3 values depending on imblearn version; accept extra outputs
    X_bal, Y_bal, *_ = smote.fit_resample(X_train_processed, Y_train)

    print("\nClass distribution AFTER SMOTE (training set):")
    print(Counter(Y_bal))

    # Actual training pipeline
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("model", models["xgboost"])
    ])

    pipeline.fit(X_train, Y_train)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    return pipeline, X_train, Y_train, X_test,  Y_test, preprocessor
