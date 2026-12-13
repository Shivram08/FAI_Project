"""Out-of-fold stacking and voting experiments on the development set."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from phase2.common import (
    RANDOM_STATE, load_full_dataset, split_data, get_cv,
    build_preprocessor, cross_validate_model, compute_metrics,
    optimize_threshold, save_results,
)
from phase2.baselines import get_baseline_models
from phase2.neural_network import MLPClassifier
from phase2.feature_selection import mutual_information_selector, rfe_selector

BASE_MODELS = ["Random Forest", "Gradient Boosting", "Logistic Regression"]


def get_base_predictions(X_train, y_train, X_val, base_models=None, selectors=None):
    """Build inner OOF meta-training features and outer validation features."""
    base_models = BASE_MODELS if base_models is None else base_models
    selectors = {} if selectors is None else selectors
    factories = get_baseline_models()
    factories["Neural Network"] = lambda: MLPClassifier(
        hidden_layers=(32, 16), epochs=20, class_weight=True,
        dropout=0.2, weight_decay=0.001,
    )

    meta_train = np.zeros((len(X_train), len(base_models)))
    meta_val = np.zeros((len(X_val), len(base_models)))

    preprocessor = build_preprocessor(X_train)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)

    for i, name in enumerate(base_models):
        factory = factories[name]
        selector_factory = selectors.get(name)

        # Inner CV fits preprocessing and feature selection on each inner fold.
        _, oof = cross_validate_model(
            factory, X_train, y_train, selector_factory=selector_factory,
        )
        meta_train[:, i] = oof

        # Fit a fresh selector and base model on the complete outer training fold.
        X_tr, X_va = X_train_processed, X_val_processed
        if selector_factory is not None:
            selector = selector_factory()
            X_tr = selector.fit_transform(X_tr, y_train)
            X_va = selector.transform(X_va)

        model = factory()
        model.fit(X_tr, y_train)
        meta_val[:, i] = model.predict_proba(X_va)[:, 1]

    return meta_train, meta_val


def fit_meta_predict(meta_train, y_train, meta_val, class_weight=None):
    model = LogisticRegression(
        max_iter=1000, random_state=RANDOM_STATE, class_weight=class_weight,
    )
    model.fit(meta_train, y_train)
    return model.predict_proba(meta_val)[:, 1]


def stacking_predict(X_train, y_train, X_val, base_models=None,
                     class_weight=None, selectors=None):
    """Predict with one fitted stack; also usable for final held-out evaluation."""
    meta_train, meta_val = get_base_predictions(
        X_train, y_train, X_val, base_models, selectors,
    )
    return fit_meta_predict(meta_train, y_train, meta_val, class_weight)


def optimize_weights(predictions, y):
    """Search the 66 three-model weight combinations using inner OOF AUC."""
    best_score, best_weights = -np.inf, None
    for i in range(11):
        for j in range(11 - i):
            weights = np.array([i, j, 10 - i - j]) / 10
            score = roc_auc_score(y, predictions @ weights)
            if score > best_score:
                best_score, best_weights = score, weights
    return best_weights


def experiment_groups():
    """Group experiments that can share the same fitted base predictions."""
    four_models = BASE_MODELS + ["Neural Network"]
    selectors_14 = {
        "Random Forest": lambda: mutual_information_selector(14),
        "Gradient Boosting": lambda: rfe_selector(42),
    }
    selectors_42 = {
        "Random Forest": lambda: mutual_information_selector(42),
        "Gradient Boosting": lambda: rfe_selector(42),
    }
    selectors_nn = {
        **selectors_42, "Neural Network": lambda: rfe_selector(42),
    }
    # Each tuple: base models, selectors, {experiment: class weight}, voting flag.
    return [
        (BASE_MODELS, {}, {"stacking": None, "stacking_balanced": "balanced"}, True),
        (four_models, {}, {"stacking_nn": None, "stacking_nn_balanced": "balanced"}, False),
        (BASE_MODELS, selectors_14, {"stacking_fs14": "balanced"}, False),
        (BASE_MODELS, selectors_42, {"stacking_fs42": "balanced"}, False),
        (four_models, selectors_nn, {"stacking_nn_fs": "balanced"}, False),
    ]


def run_experiments():
    X, y = load_full_dataset()
    X_dev, _, y_dev, _ = split_data(X, y)
    rows, oof = [], {}

    for base_models, selectors, stacks, voting in experiment_groups():
        print("\nExperiments:", ", ".join(stacks))
        for fold, (train_idx, val_idx) in enumerate(
            get_cv().split(X_dev, y_dev), start=1,
        ):
            print(f"Fold {fold}")
            X_train, y_train = X_dev.iloc[train_idx], y_dev.iloc[train_idx]
            X_val, y_val = X_dev.iloc[val_idx], y_dev.iloc[val_idx]
            meta_train, meta_val = get_base_predictions(
                X_train, y_train, X_val, base_models, selectors,
            )

            predictions = {
                name: fit_meta_predict(meta_train, y_train, meta_val, weight)
                for name, weight in stacks.items()
            }
            if voting:
                weights = optimize_weights(meta_train, y_train)
                print("RF, GB, LR weights:", weights)
                predictions["Soft Voting"] = meta_val.mean(axis=1)
                predictions["Weighted Voting"] = meta_val @ weights

            for name, probabilities in predictions.items():
                if name not in oof:
                    oof[name] = np.zeros(len(y_dev))
                oof[name][val_idx] = probabilities
                rows.append({"Model": name, "Fold": fold,
                             **compute_metrics(y_val, probabilities)})

    folds = pd.DataFrame(rows)
    summary = []
    for name, subset in folds.groupby("Model", sort=False):
        # Descriptive development estimate, not independent threshold evaluation.
        threshold, _ = optimize_threshold(y_dev, oof[name])
        tuned = compute_metrics(y_dev, oof[name], threshold)
        summary.append({
            "Model": name, "F1": subset["F1"].mean(),
            "F1_Std": subset["F1"].std(), "ROC_AUC": subset["ROC_AUC"].mean(),
            "Precision": subset["Precision"].mean(), "Recall": subset["Recall"].mean(),
            "Optimized_Threshold": threshold, "Optimized_F1": tuned["F1"],
            "Optimized_Precision": tuned["Precision"], "Optimized_Recall": tuned["Recall"],
        })

    summary = pd.DataFrame(summary)
    save_results(folds, "ensemble_fold_results.csv")
    save_results(summary, "ensemble_results.csv")
    save_results(pd.DataFrame({
        "Student_Index": X_dev.index, "at_risk": y_dev.to_numpy(), **oof,
    }), "ensemble_oof_predictions.csv")
    print("\n--- Ensemble Results ---")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    run_experiments()
