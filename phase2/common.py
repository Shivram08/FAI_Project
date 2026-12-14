from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
    accuracy_score,
    average_precision_score,
)

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_FOLDS = 5

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "datasets" / "student-mat.csv"
RESULTS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"


def load_full_dataset():
    df = pd.read_csv(DATA_PATH, sep=None, engine="python")

    # Predict risk before any of the three grades are available.
    y = (df["G3"] < 10).astype(int)
    y.name = "at_risk"

    X = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")

    return X, y


def split_data(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def get_cv():
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def build_preprocessor(X):
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()

    categorical_features = X.columns.difference(numeric_features, sort=False).tolist()

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", MinMaxScaler(clip=True)),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def compute_metrics(y_true, y_proba, threshold=0.5):
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)

    return {
        "Threshold": threshold,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_proba),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Average_Precision": average_precision_score(y_true, y_proba),
    }


def optimize_threshold(y_true, y_proba):
    y_proba = np.asarray(y_proba)
    thresholds = np.linspace(0.05, 0.95, 91)

    scores = [f1_score(y_true, y_proba >= threshold, zero_division=0) for threshold in thresholds]

    best_idx = np.argmax(scores)

    return float(thresholds[best_idx]), float(scores[best_idx])


def cross_validate_model(model_factory, X, y, selector_factory=None):
    cv = get_cv()

    fold_results = []
    oof_predictions = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        start = perf_counter()
        preprocessor = build_preprocessor(X_train)

        X_train_processed = preprocessor.fit_transform(X_train)
        X_val_processed = preprocessor.transform(X_val)
        if selector_factory is not None:
            selector = selector_factory()

            X_train_processed = selector.fit_transform(X_train_processed, y_train)

            X_val_processed = selector.transform(X_val_processed)

        model = model_factory()
        model.fit(X_train_processed, y_train)

        training_time = perf_counter() - start

        start = perf_counter()
        probabilities = model.predict_proba(X_val_processed)[:, 1]
        inference_time = perf_counter() - start

        oof_predictions[val_idx] = probabilities

        metrics = compute_metrics(y_val, probabilities)

        metrics.update(
            {
                "Fold": fold,
                "Training_Time": training_time,
                "Inference_Time": inference_time,
                "Features": X_train_processed.shape[1],
            }
        )

        fold_results.append(metrics)

    return pd.DataFrame(fold_results), oof_predictions


def summarize_folds(folds, y, oof):
    # Average the default scores by fold, then tune one threshold across all students.
    threshold, _ = optimize_threshold(y, oof)
    tuned = compute_metrics(y, oof, threshold)
    summary = {
        "F1": folds["F1"].mean(),
        "F1_Std": folds["F1"].std(),
        "ROC_AUC": folds["ROC_AUC"].mean(),
        "Precision": folds["Precision"].mean(),
        "Recall": folds["Recall"].mean(),
    }
    if "Training_Time" in folds:
        summary["Training_Time"] = folds["Training_Time"].mean()
    for metric in ["Threshold", "F1", "Precision", "Recall"]:
        summary["Optimized_" + metric] = tuned[metric]
    return summary


def save_results(results, filename):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    path = RESULTS_DIR / filename
    results.to_csv(path, index=False)

    print(f"Results saved to: {path}")
