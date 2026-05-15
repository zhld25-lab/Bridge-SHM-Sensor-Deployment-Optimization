"""Baseline bridge damage detection models."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .feature_engineering import split_modal_features_and_labels


def _build_models(random_state: int) -> Dict[str, object]:
    """Create baseline classifiers with imbalance-aware settings."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced",
            random_state=random_state,
            min_samples_leaf=2,
        ),
        "SVM": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        kernel="rbf",
                        class_weight="balanced",
                        probability=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _predict_scores(model, x_test: pd.DataFrame) -> np.ndarray | None:
    """Return damage-class scores for ROC-AUC when the model supports them."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x_test)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(x_test)
    return None


def _test_metrics(y_true, y_pred, y_score) -> Dict[str, float]:
    """Calculate test-set metrics for an imbalanced binary task."""
    metrics = {
        "test_accuracy": accuracy_score(y_true, y_pred),
        "test_precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "test_recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "test_macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    try:
        metrics["test_roc_auc"] = roc_auc_score(y_true, y_score) if y_score is not None else np.nan
    except ValueError:
        metrics["test_roc_auc"] = np.nan
    return metrics


def train_and_evaluate_baselines(
    df: pd.DataFrame,
    tables_dir: Path,
    models_dir: Path,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, object, Dict[str, object]]:
    """Train Logistic Regression, Random Forest, and SVM baselines."""
    x, y = split_modal_features_and_labels(df)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=y,
    )

    models = _build_models(random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "macro_f1": "f1_macro",
        "roc_auc": "roc_auc",
    }

    rows = []
    fitted_models = {}
    reports = {}
    for model_name, model in models.items():
        cv_scores = cross_validate(
            model,
            x_train,
            y_train,
            cv=cv,
            scoring=scoring,
            error_score=np.nan,
        )
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        y_score = _predict_scores(model, x_test)

        row = {"model": model_name}
        for metric in scoring:
            values = cv_scores[f"test_{metric}"]
            row[f"cv_{metric}_mean"] = np.nanmean(values)
            row[f"cv_{metric}_std"] = np.nanstd(values)
        row.update(_test_metrics(y_test, y_pred, y_score))
        rows.append(row)
        fitted_models[model_name] = model
        reports[model_name] = {
            "y_test": y_test,
            "y_pred": y_pred,
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "classification_report": classification_report(
                y_test,
                y_pred,
                target_names=["undamaged", "damaged"],
                zero_division=0,
            ),
        }

    comparison = pd.DataFrame(rows).sort_values("test_macro_f1", ascending=False)
    tables_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(tables_dir / "baseline_model_comparison.csv", index=False)

    best_model_name = comparison.iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    joblib.dump(best_model, models_dir / "best_baseline_model.joblib")
    (tables_dir / "best_baseline_classification_report.txt").write_text(
        reports[best_model_name]["classification_report"],
        encoding="utf-8",
    )
    return comparison, best_model, reports[best_model_name]

