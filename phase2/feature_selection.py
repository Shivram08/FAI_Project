import pandas as pd
import numpy as np

from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel

from sklearn.feature_selection import (
    SelectKBest,
    mutual_info_classif
)

from phase2.common import (
    RANDOM_STATE,
    load_full_dataset,
    split_data,
    cross_validate_model,
    compute_metrics,
    optimize_threshold,
    save_results
)

from phase2.baselines import get_baseline_models


FEATURE_COUNTS = [14, 28, 42]


def discrete_mutual_information(X, y):
    # Convert each feature's distinct values into integer codes
    X_discrete = np.column_stack([
        np.unique(X[:, i], return_inverse=True)[1]
        for i in range(X.shape[1])
    ])

    return mutual_info_classif(
        X_discrete,
        y,
        discrete_features=True,
        random_state=RANDOM_STATE
    )


def mutual_information_selector(k):
    return SelectKBest(
        score_func=discrete_mutual_information,
        k=k
    )

def run_feature_selection(method_name, selector_factory, filename):
    X, y = load_full_dataset()
    X_dev, _, y_dev, _ = split_data(X, y)

    models = get_baseline_models()

    results = []
    all_folds = []

    for model_name in ["Random Forest", "Gradient Boosting"]:
        for k in FEATURE_COUNTS:

            print(f"Evaluating {method_name}: {model_name} "
                  f"with {k} features...")

            folds, oof = cross_validate_model(
                models[model_name],
                X_dev,
                y_dev,
                selector_factory=lambda: selector_factory(k)
            )

            threshold, _ = optimize_threshold(y_dev, oof)
            tuned = compute_metrics(y_dev, oof, threshold)

            results.append({
                "Method": method_name,
                "Model": model_name,
                "Features": k,
                "F1": folds["F1"].mean(),
                "F1_Std": folds["F1"].std(),
                "ROC_AUC": folds["ROC_AUC"].mean(),
                "Precision": folds["Precision"].mean(),
                "Recall": folds["Recall"].mean(),
                "Training_Time": folds["Training_Time"].mean(),
                "Optimized_Threshold": threshold,
                "Optimized_F1": tuned["F1"],
                "Optimized_Precision": tuned["Precision"],
                "Optimized_Recall": tuned["Recall"]
            })

            folds.insert(0, "Model", model_name)
            folds.insert(0, "Method", method_name)

            all_folds.append(folds)

    results_df = pd.DataFrame(results)
    folds_df = pd.concat(all_folds, ignore_index=True)

    save_results(results_df, f"{filename}_results.csv")
    save_results(folds_df, f"{filename}_folds.csv")

    print(f"\n--- {method_name} Results ---")
    print(results_df.round(4).to_string(index=False))

def rfe_selector(k):
    estimator = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    return RFE(
        estimator=estimator,
        n_features_to_select=k,
        step=1
    )

def l1_selector(k):
    estimator = LogisticRegression(
        l1_ratio=1.0,
        solver="liblinear",
        C=1.0,
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    return SelectFromModel(
        estimator=estimator,
        threshold=-np.inf,
        max_features=k
    )



if __name__ == "__main__":

    run_feature_selection(
        "Mutual Information",
        mutual_information_selector,
        "mutual_information"
    )

    run_feature_selection(
        "Recursive Feature Elimination",
        rfe_selector,
        "rfe"
    )

    run_feature_selection(
        "L1 Regularization",
        l1_selector,
        "l1"
    )