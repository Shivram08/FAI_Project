import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier

from student_project.student_project import RandomForest

from phase2.common import (
    RANDOM_STATE,
    load_full_dataset,
    split_data,
    cross_validate_model,
    compute_metrics,
    optimize_threshold,
    save_results
)


def get_baseline_models():
    return {
        "Dummy": lambda: DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": lambda: LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ),

        "Random Forest": lambda: RandomForest(
            n_estimators=50,
            max_depth=5,
            random_state=RANDOM_STATE
        ),

        "Gradient Boosting": lambda: GradientBoostingClassifier(
            random_state=RANDOM_STATE
        )
    }

def run_baselines():
    X, y = load_full_dataset()
    X_dev, _, y_dev, _ = split_data(X, y)

    all_fold_results = []
    summary_results = []
    tuned_results = []

    oof_results = pd.DataFrame({
        "Student_Index": X_dev.index,
        "at_risk": y_dev.to_numpy()
    })

    for name, factory in get_baseline_models().items():
        print(f"\nEvaluating {name}...")

        folds, oof = cross_validate_model(
            factory, X_dev, y_dev
        )

        folds.insert(0, "Model", name)
        all_fold_results.append(folds)

        oof_results[name] = oof

        summary_results.append({
            "Model": name,
            "F1": folds["F1"].mean(),
            "F1_Std": folds["F1"].std(),
            "ROC_AUC": folds["ROC_AUC"].mean(),
            "ROC_AUC_Std": folds["ROC_AUC"].std(),
            "Precision": folds["Precision"].mean(),
            "Recall": folds["Recall"].mean(),
            "Accuracy": folds["Accuracy"].mean(),
            "Average_Precision": folds["Average_Precision"].mean(),
            "Training_Time": folds["Training_Time"].mean(),
            "Inference_Time": folds["Inference_Time"].mean()
        })

        threshold, _ = optimize_threshold(y_dev, oof)

        for label, value in [
            ("Default", 0.5),
            ("Optimized", threshold)
        ]:
            metrics = compute_metrics(y_dev, oof, value)

            tuned_results.append({
                "Model": name,
                "Configuration": label,
                **metrics
            })

    fold_df = pd.concat(all_fold_results, ignore_index=True)
    summary_df = pd.DataFrame(summary_results)
    tuned_df = pd.DataFrame(tuned_results)

    save_results(fold_df, "baseline_fold_results.csv")
    save_results(summary_df, "baseline_summary.csv")
    save_results(tuned_df, "baseline_threshold_results.csv")
    save_results(oof_results, "baseline_oof_predictions.csv")

    print("\n--- Cross-Validation Results ---")
    print(summary_df.round(4).to_string(index=False))

    print("\n--- Threshold Comparison (Pooled OOF) ---")
    print(tuned_df.round(4).to_string(index=False))


if __name__ == "__main__":
    run_baselines()