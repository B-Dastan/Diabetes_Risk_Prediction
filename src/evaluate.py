# src/evaluate.py

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    roc_curve,
    confusion_matrix
)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE


def evaluate_pipeline(final_pipeline, X_train, Y_train, X_test, Y_test, preprocessor, models, show_plots=True):

    # Final model predictions
    Y_pred = final_pipeline.predict(X_test)
    Y_prob = final_pipeline.predict_proba(X_test)[:, 1]

    print("\n=== Final Model Evaluation ===")
    print(classification_report(Y_test, Y_pred))
    print(f"Accuracy : {accuracy_score(Y_test, Y_pred):.4f}")
    print(f"Precision: {precision_score(Y_test, Y_pred):.4f}")
    print(f"Recall   : {recall_score(Y_test, Y_pred):.4f}")
    print(f"F1-score : {f1_score(Y_test, Y_pred):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(Y_test, Y_prob):.4f}")

    if show_plots:
        plot_roc_curves(final_pipeline, X_train, Y_train,
                        X_test, Y_test, preprocessor, models)
        plot_pr_curves(final_pipeline, X_train, Y_train,
                       X_test, Y_test, preprocessor, models)
        plot_calibration_curves(final_pipeline, X_train,
                                Y_train, X_test, Y_test, preprocessor, models)
        plot_confusion_matrix(Y_test, Y_pred)
        plot_feature_importance(final_pipeline)


def plot_pr_curves(final_pipeline, X_train, Y_train, X_test, Y_test, preprocessor, models):
    plt.figure()

    # Final model
    Y_prob_final = final_pipeline.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(Y_test, Y_prob_final)
    ap = average_precision_score(Y_test, Y_prob_final)
    plt.plot(recall, precision, linewidth=2,
             label=f"Final Model (AP={ap:.3f})")

    # Baseline models
    for name, model in models.items():
        if model.__class__ == final_pipeline.named_steps["model"].__class__:
            continue

        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("model", model)
        ])

        pipeline.fit(X_train, Y_train)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        precision, recall, _ = precision_recall_curve(Y_test, y_prob)
        ap = average_precision_score(Y_test, y_prob)
        plt.plot(recall, precision, linestyle="--",
                 label=f"{name} (AP={ap:.3f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve Comparison")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_calibration_curves(final_pipeline, X_train, Y_train, X_test, Y_test, preprocessor, models, n_bins=10):
    plt.figure()

    # Final model
    Y_prob_final = final_pipeline.predict_proba(X_test)[:, 1]
    frac_pos, mean_pred = calibration_curve(
        Y_test, Y_prob_final, n_bins=n_bins
    )
    plt.plot(mean_pred, frac_pos, marker="o",
             label="Final Model")

    # Baseline models
    for name, model in models.items():
        if model.__class__ == final_pipeline.named_steps["model"].__class__:
            continue

        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("model", model)
        ])

        pipeline.fit(X_train, Y_train)
        Y_prob = pipeline.predict_proba(X_test)[:, 1]

        frac_pos, mean_pred = calibration_curve(
            Y_test, Y_prob, n_bins=n_bins
        )

        plt.plot(mean_pred, frac_pos, marker="o", linestyle="--",
                 label=name)

    plt.plot([0, 1], [0, 1], linestyle=":", color="gray")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title("Calibration (Reliability) Curve")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_roc_curves(final_pipeline, X_train, Y_train, X_test, Y_test, preprocessor, models):

    plt.figure()

    # Final model ROC
    Y_prob_final = final_pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(Y_test, Y_prob_final)
    auc = roc_auc_score(Y_test, Y_prob_final)
    plt.plot(fpr, tpr, linewidth=2, label=f"Final Model (AUC={auc:.3f})")

    # Baseline / comparison models
    for name, model in models.items():
        if model.__class__ == final_pipeline.named_steps["model"].__class__:
            continue

        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("model", model)
        ])

        pipeline.fit(X_train, Y_train)
        Y_prob = pipeline.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(Y_test, Y_prob)
        auc = roc_auc_score(Y_test, Y_prob)
        plt.plot(fpr, tpr, linestyle="--", label=f"{name} (AUC={auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle=":")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison Across Models")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(Y_true, Y_pred):
    conf_matx = confusion_matrix(Y_true, Y_pred)

    plt.figure()
    plt.imshow(conf_matx)
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1])
    plt.yticks([0, 1])
    plt.tight_layout()
    plt.show()


def plot_feature_importance(pipeline, top_n=10):
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]

    if not hasattr(model, "feature_importances_"):
        print("Feature importance not available for this model.")
        return

    numeric_features = preprocessor.transformers_[0][2]
    categorical_features = (
        preprocessor.transformers_[1][1]
        .named_steps["onehot"]
        .get_feature_names_out(preprocessor.transformers_[1][2])
    )

    feature_names = list(numeric_features) + list(categorical_features)
    importances = model.feature_importances_

    fi = (
        pd.Series(importances, index=feature_names)
        .sort_values(ascending=False)
        .head(top_n)
    )

    plt.figure()
    fi.plot(kind="bar")
    plt.title("Top Feature Importances")
    plt.xlabel("Feature")
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.show()
