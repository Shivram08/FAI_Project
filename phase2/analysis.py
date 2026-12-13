import pandas as pd

from phase2.common import RESULTS_DIR, save_results

from collections import Counter
from itertools import combinations

import numpy as np

from phase2.common import (
    load_full_dataset,
    split_data,
    get_cv,
    build_preprocessor
)

from phase2.feature_selection import (
    mutual_information_selector,
    rfe_selector,
    l1_selector
)


def load_fold_results():
    baseline = pd.read_csv(
        RESULTS_DIR / "baseline_fold_results.csv"
    )

    neural = pd.read_csv(
        RESULTS_DIR / "nn_feature_selection_folds.csv"
    )

    ensemble = pd.read_csv(
        RESULTS_DIR / "ensemble_fold_results.csv"
    )

    neural["Model"] = (
        neural["Configuration"] + " | " + neural["Selection"]
    )

    return baseline, neural, ensemble

def compare_models():
    baseline, neural, ensemble = load_fold_results()

    columns = [
        "Model", "Fold", "F1",
        "ROC_AUC", "Precision", "Recall", "Accuracy"
    ]

    results = pd.concat([
        baseline[columns],
        neural[columns],
        ensemble[columns]
    ], ignore_index=True)

    summary = results.groupby("Model").agg(
        F1=("F1", "mean"),
        F1_Std=("F1", "std"),
        ROC_AUC=("ROC_AUC", "mean"),
        Precision=("Precision", "mean"),
        Recall=("Recall", "mean"),
        Accuracy=("Accuracy", "mean")
    ).reset_index()

    summary = summary.sort_values(
        "F1", ascending=False
    )

    save_results(summary, "consolidated_results.csv")

    print("\n--- Consolidated Model Comparison ---")
    print(summary.round(4).to_string(index=False))

    return results

def paired_comparison(results, reference, candidate):
    metrics = ["F1", "ROC_AUC", "Precision", "Recall"]

    ref = results[results["Model"] == reference]
    cand = results[results["Model"] == candidate]

    paired = cand.merge(
        ref,
        on="Fold",
        suffixes=("_Candidate", "_Reference"),
        validate="one_to_one"
    )

    if len(paired) != 5:
        raise ValueError(
            f"Expected five matched folds: {reference} vs {candidate}"
        )

    comparison = {
        "Reference": reference,
        "Candidate": candidate
    }

    for metric in metrics:
        difference = (
            paired[f"{metric}_Candidate"]
            - paired[f"{metric}_Reference"]
        )

        comparison[f"{metric}_Gain"] = difference.mean()
        comparison[f"{metric}_Wins"] = (difference > 1e-10).sum()

    return comparison

def run_ablation_analysis(results):
    comparisons = [
        # Neural network versus Phase 1
        (
            "Gradient Boosting",
            "Combined Shorter Weighted | All Features"
        ),

        # Effect of neural network regularization
        (
            "Shorter Weighted | All Features",
            "Combined Shorter Weighted | All Features"
        ),

        # Effect of feature selection on the MLP
        (
            "Combined Shorter Weighted | All Features",
            "Combined Shorter Weighted | RFE-42"
        ),

        # Effect of class weighting on stacking
        (
            "stacking",
            "stacking_balanced"
        ),

        # Effect of adding the MLP to stacking
        (
            "stacking_balanced",
            "stacking_nn_balanced"
        ),

        # Effect of feature selection on stacking
        (
            "stacking_balanced",
            "stacking_fs42"
        ),

        # Stacking versus Phase 1
        (
            "Gradient Boosting",
            "stacking_balanced"
        ),

        # Weighted versus equal voting
        (
            "Soft Voting",
            "Weighted Voting"
        )
    ]

    rows = [
        paired_comparison(results, reference, candidate)
        for reference, candidate in comparisons
    ]

    summary = pd.DataFrame(rows)

    save_results(summary, "ablation_results.csv")

    print("\n--- Paired Ablation Analysis ---")
    print(summary.round(4).to_string(index=False))

def analyze_feature_selection():
    baseline = pd.read_csv(
        RESULTS_DIR / "baseline_fold_results.csv"
    )

    methods = {
        "MI": "mutual_information",
        "RFE": "rfe",
        "L1": "l1"
    }

    rows = []

    for method, filename in methods.items():

        files = list(
            RESULTS_DIR.glob(f"{filename}*fold*.csv")
        )

        if len(files) != 1:
            raise ValueError(
                f"Expected one fold results file for "
                f"{method}, found: {files}"
            )

        selected = pd.read_csv(files[0])

        for (model, k), group in selected.groupby(
            ["Model", "Features"]
        ):
            candidate = f"{model} | {method}-{int(k)}"

            group = group.copy()
            group["Model"] = candidate

            results = pd.concat(
                [baseline, group],
                ignore_index=True
            )

            comparison = paired_comparison(
                results, model, candidate
            )

            comparison["Method"] = method
            comparison["Features"] = k
            comparison["F1"] = group["F1"].mean()
            comparison["ROC_AUC"] = group["ROC_AUC"].mean()

            rows.append(comparison)

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(
        "F1_Gain", ascending=False
    )

    save_results(
        summary, "feature_selection_ablation.csv"
    )

    print("\n--- Feature Selection Ablation ---")

    print(summary[[
        "Candidate",
        "F1",
        "F1_Gain",
        "F1_Wins",
        "ROC_AUC",
        "ROC_AUC_Gain"
    ]].round(4).to_string(index=False))


def analyze_feature_stability():
    X, y = load_full_dataset()
    X_dev, _, y_dev, _ = split_data(X, y)

    methods = {
        "MI": mutual_information_selector,
        "RFE": rfe_selector,
        "L1": l1_selector
    }

    stability_rows = []
    frequency_rows = []

    for method, factory in methods.items():

        for k in [14, 28, 42]:

            selected_sets = []
            counts = Counter()

            for train_idx, _ in get_cv().split(
                X_dev, y_dev
            ):
                X_train = X_dev.iloc[train_idx]
                y_train = y_dev.iloc[train_idx]

                preprocessor = build_preprocessor(
                    X_train
                )

                X_processed = preprocessor.fit_transform(
                    X_train
                )

                feature_names = np.asarray(
                    preprocessor.get_feature_names_out()
                )

                selector = factory(k)
                selector.fit(X_processed, y_train)

                selected = set(
                    feature_names[selector.get_support()]
                )

                selected_sets.append(selected)
                counts.update(selected)

            # Measure overlap between every pair of folds
            overlaps = [
                len(a & b) / len(a | b)
                for a, b in combinations(selected_sets, 2)
            ]

            stability_rows.append({
                "Method": method,
                "Features": k,
                "Mean_Jaccard": np.mean(overlaps)
            })

            for feature, count in counts.items():

                frequency_rows.append({
                    "Method": method,
                    "Features": k,
                    "Feature": feature,
                    "Selected_Folds": count,
                    "Frequency": count / len(selected_sets)
                })

    stability = pd.DataFrame(stability_rows)

    frequency = pd.DataFrame(
        frequency_rows
    ).sort_values(
        ["Method", "Features", "Frequency"],
        ascending=[True, True, False]
    )

    save_results(
        stability, "feature_stability.csv"
    )

    save_results(
        frequency, "feature_frequency.csv"
    )

    print("\n--- Feature Selection Stability ---")

    print(stability.pivot(
        index="Method",
        columns="Features",
        values="Mean_Jaccard"
    ).round(4))

    print("\n--- Consistently Selected Features (k=14) ---")

    print(frequency[
        (frequency["Features"] == 14)
        & (frequency["Frequency"] == 1.0)
    ].to_string(index=False))


if __name__ == "__main__":
    results = compare_models()

    run_ablation_analysis(results)

    analyze_feature_selection()

    analyze_feature_stability()