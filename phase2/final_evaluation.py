"""Evaluate the frozen Phase 2 shortlist on the untouched test partition."""

from math import isclose

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from phase2.common import (
    RESULTS_DIR,
    load_full_dataset,
    split_data,
    build_preprocessor,
    cross_validate_model,
    optimize_threshold,
    compute_metrics,
    save_results,
)
from phase2.baselines import get_baseline_models
from phase2.feature_selection import mutual_information_selector, rfe_selector
from phase2.neural_network import MLPClassifier
from phase2.stacking import get_base_predictions, fit_meta_predict


def model_specs():
    factories = get_baseline_models()
    rf = factories["Random Forest"]
    gb = factories["Gradient Boosting"]

    def mlp():
        return MLPClassifier(
            hidden_layers=(32, 16), epochs=20, class_weight=True, dropout=0.2, weight_decay=0.001
        )

    # Model name, factory, selector factory, original OOF threshold and F1.
    return [
        ("Logistic Regression", factories["Logistic Regression"], None, 0.21, 0.5304),
        ("Random Forest", rf, None, 0.19, 0.5385),
        ("Gradient Boosting", gb, None, 0.12, 0.5228),
        ("RF + RFE-14", rf, lambda: rfe_selector(14), 0.05, 0.5075),
        ("RF + MI-14", rf, lambda: mutual_information_selector(14), 0.11, 0.5267),
        ("RF + MI-42", rf, lambda: mutual_information_selector(42), 0.15, 0.5405),
        ("GB + RFE-42", gb, lambda: rfe_selector(42), 0.17, 0.5220),
        ("Regularized MLP", mlp, None, 0.40, 0.5235),
        ("Regularized MLP + RFE-42", mlp, lambda: rfe_selector(42), 0.42, 0.5402),
    ]


ENSEMBLES = [
    ("Balanced Stacking", "stacking_balanced", 0.41, 0.5231),
    ("Balanced Stacking FS-42", "stacking_fs42", 0.39, 0.5407),
    ("Soft Voting", "Soft Voting", 0.13, 0.5399),
]


def freeze_thresholds(X_dev, y_dev, specs):
    """Reconstruct standalone OOF thresholds and reuse nested ensemble OOF."""
    rows = []

    def record(name, probabilities, expected_threshold, expected_f1):
        threshold, score = optimize_threshold(y_dev, probabilities)
        # Several cutoffs can tie on F1. Allow only floating-point noise in the grid.
        if not isclose(threshold, expected_threshold, rel_tol=0, abs_tol=1e-12):
            raise ValueError(
                f"Development threshold mismatch for {name}: "
                f"expected {expected_threshold:.2f}, observed {threshold:.2f}"
            )
        # The original development scores were rounded to four decimals.
        if not isclose(score, expected_f1, rel_tol=0, abs_tol=0.00015):
            raise ValueError(
                f"Development F1 mismatch for {name}: "
                f"expected {expected_f1:.4f}, observed {score:.4f}"
            )
        rows.append(
            {
                "Model": name,
                "Tuned_Threshold": threshold,
                "Development_OOF_F1": score,
                "Previous_OOF_F1": expected_f1,
            }
        )
        print(f"{name}: threshold={threshold:.2f}, OOF F1={score:.4f}")

    for name, factory, selector, expected_threshold, expected_f1 in specs:
        _, oof = cross_validate_model(factory, X_dev, y_dev, selector_factory=selector)
        record(name, oof, expected_threshold, expected_f1)

    ensemble_oof = pd.read_csv(RESULTS_DIR / "ensemble_oof_predictions.csv")
    if not np.array_equal(ensemble_oof["Student_Index"], X_dev.index):
        raise ValueError("Ensemble OOF rows do not match the development split.")
    if not np.array_equal(ensemble_oof["at_risk"], np.asarray(y_dev)):
        raise ValueError("Ensemble OOF labels do not match the development split.")

    for name, column, expected_threshold, expected_f1 in ENSEMBLES:
        record(name, ensemble_oof[column].to_numpy(), expected_threshold, expected_f1)

    thresholds = pd.DataFrame(rows)
    save_results(thresholds, "final_thresholds.csv")
    return thresholds.set_index("Model")["Tuned_Threshold"].to_dict()


def fit_predict_models(X_dev, y_dev, X_test, specs):
    """Train on all development rows; return probabilities without test labels."""
    preprocessor = build_preprocessor(X_dev)
    X_train = preprocessor.fit_transform(X_dev)
    X_test_processed = preprocessor.transform(X_test)

    majority_class = int(y_dev.value_counts().idxmax())
    predictions = {
        "Dummy": np.full(len(X_test), majority_class, dtype=float),
        "All Positive": np.ones(len(X_test)),
    }

    for name, factory, selector_factory, _, _ in specs:
        train_features, test_features = X_train, X_test_processed
        if selector_factory is not None:
            selector = selector_factory()
            train_features = selector.fit_transform(X_train, y_dev)
            test_features = selector.transform(X_test_processed)
        model = factory()
        model.fit(train_features, y_dev)
        predictions[name] = model.predict_proba(test_features)[:, 1]

    # Reuse base predictions for balanced stacking and soft voting.
    meta_train, meta_test = get_base_predictions(X_dev, y_dev, X_test)
    predictions["Balanced Stacking"] = fit_meta_predict(
        meta_train, y_dev, meta_test, class_weight="balanced"
    )
    predictions["Soft Voting"] = meta_test.mean(axis=1)

    selectors = {
        "Random Forest": lambda: mutual_information_selector(42),
        "Gradient Boosting": lambda: rfe_selector(42),
    }
    meta_train, meta_test = get_base_predictions(X_dev, y_dev, X_test, selectors=selectors)
    predictions["Balanced Stacking FS-42"] = fit_meta_predict(
        meta_train, y_dev, meta_test, class_weight="balanced"
    )
    return predictions


def run_final_evaluation():
    X, y = load_full_dataset()
    X_dev, X_test, y_dev, y_test = split_data(X, y)
    if (len(y_dev), len(y_test)) != (316, 79):
        raise ValueError("Unexpected development/test split.")

    specs = model_specs()
    print("--- Freeze development thresholds ---")
    thresholds = freeze_thresholds(X_dev, y_dev, specs)

    print("\n--- Fit final models on development data ---")
    predictions = fit_predict_models(X_dev, y_dev, X_test, specs)

    # Only now use the test labels to measure predictive performance.
    rows = []
    for name, probabilities in predictions.items():
        policies = [("Default", 0.5)]
        if name in thresholds:
            policies.append(("Tuned", thresholds[name]))
        for policy, threshold in policies:
            predicted = (probabilities >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
            rows.append(
                {
                    "Model": name,
                    "Policy": policy,
                    **compute_metrics(y_test, probabilities, threshold),
                    "TN": tn,
                    "FP": fp,
                    "FN": fn,
                    "TP": tp,
                }
            )

    results = pd.DataFrame(rows)
    save_results(results, "final_test_results.csv")
    save_results(
        pd.DataFrame({"Student_Index": X_test.index, "at_risk": np.asarray(y_test), **predictions}),
        "final_test_predictions.csv",
    )

    print(f"\nTest records: {len(y_test)}; at risk: {int(y_test.sum())}")
    columns = [
        "Model",
        "Threshold",
        "F1",
        "ROC_AUC",
        "Precision",
        "Recall",
        "Accuracy",
        "Average_Precision",
        "TN",
        "FP",
        "FN",
        "TP",
    ]
    for policy in ["Default", "Tuned"]:
        print(f"\n--- Final test results: {policy} threshold ---")
        print(results.loc[results["Policy"] == policy, columns].round(4).to_string(index=False))


if __name__ == "__main__":
    run_final_evaluation()
