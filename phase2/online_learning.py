from copy import deepcopy
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split

from phase2.common import (
    RANDOM_STATE,
    load_full_dataset,
    split_data,
    get_cv,
    build_preprocessor,
    compute_metrics,
    save_results,
)

INITIAL_SIZE = 0.5
INITIAL_EPOCHS = 30
UPDATE_EPOCHS = 1
STREAM_SEEDS = range(42, 52)


def create_data_stream(stream_seed=RANDOM_STATE):
    X, y = load_full_dataset()
    X_dev, _, y_dev, _ = split_data(X, y)
    X_initial, X_stream, y_initial, y_stream = train_test_split(
        X_dev, y_dev, train_size=INITIAL_SIZE, stratify=y_dev, random_state=stream_seed
    )
    batches = [
        (X_stream.iloc[idx], y_stream.iloc[idx]) for _, idx in get_cv().split(X_stream, y_stream)
    ]
    return X_initial, y_initial, batches


def build_online_model():
    return SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=0.0001,
        learning_rate="constant",
        eta0=0.01,
        random_state=RANDOM_STATE,
    )


def train_initial_model(X, y):
    model = build_online_model()
    for _ in range(INITIAL_EPOCHS):
        model.partial_fit(X, y, classes=np.array([0, 1]))
    return model


def update_model(model, X, y):
    for _ in range(UPDATE_EPOCHS):
        model.partial_fit(X, y)
    return model


def run_online_learning(stream_seed=RANDOM_STATE):
    X_initial, y_initial, batches = create_data_stream(stream_seed)

    # Freeze preprocessing so incremental updates use the same features.
    preprocessor = build_preprocessor(X_initial)
    X_initial_processed = preprocessor.fit_transform(X_initial)
    static_model = train_initial_model(X_initial_processed, y_initial)
    online_model = deepcopy(static_model)
    retrained_model = deepcopy(static_model)

    # Only the full-retraining strategy requires historical samples.
    X_history = X_initial_processed.copy()
    y_history = np.asarray(y_initial).copy()
    results = []

    # Score each batch before its labels become available for training.
    for batch_num, (X_batch, y_batch) in enumerate(batches, start=1):
        X_processed = preprocessor.transform(X_batch)
        models = {
            "Static": static_model,
            "Online": online_model,
            "Full Retraining": retrained_model,
        }

        for name, model in models.items():
            start = perf_counter()
            probabilities = model.predict_proba(X_processed)[:, 1]
            inference_time = perf_counter() - start
            metrics = compute_metrics(y_batch, probabilities)

            update_time = 0.0
            training_samples = 0
            if name == "Online":
                start = perf_counter()
                update_model(online_model, X_processed, y_batch)
                update_time = perf_counter() - start
                training_samples = len(y_batch)
            elif name == "Full Retraining":
                start = perf_counter()
                X_history = np.concatenate([X_history, X_processed], axis=0)
                y_history = np.concatenate([y_history, np.asarray(y_batch)])
                retrained_model = train_initial_model(X_history, y_history)
                update_time = perf_counter() - start
                training_samples = len(y_history)

            results.append(
                {
                    "Model": name,
                    "Batch": batch_num,
                    "Samples": len(y_batch),
                    **metrics,
                    "Training_Samples": training_samples,
                    "Inference_Time": inference_time,
                    "Update_Time": update_time,
                }
            )

    return pd.DataFrame(results)


def summarize_batches(batches, group_columns):
    return (
        batches.groupby(group_columns)
        .agg(
            F1=("F1", "mean"),
            F1_Std=("F1", "std"),
            ROC_AUC=("ROC_AUC", "mean"),
            Precision=("Precision", "mean"),
            Recall=("Recall", "mean"),
            Accuracy=("Accuracy", "mean"),
            Average_Precision=("Average_Precision", "mean"),
            Training_Samples=("Training_Samples", "sum"),
            Update_Time=("Update_Time", "sum"),
        )
        .reset_index()
    )


def run_robustness_experiments():
    results = []
    for seed in STREAM_SEEDS:
        print(f"Evaluating stream seed {seed}...")
        batches = run_online_learning(stream_seed=seed)
        if seed == RANDOM_STATE:
            save_results(batches, "online_retraining_batches.csv")
            save_results(summarize_batches(batches, ["Model"]), "online_retraining_summary.csv")
        results.append(batches.assign(Seed=seed))

    all_batches = pd.concat(results, ignore_index=True)
    streams = summarize_batches(all_batches, ["Seed", "Model"]).drop(
        columns=["F1_Std", "Training_Samples"]
    )
    summary = (
        streams.groupby("Model")
        .agg(
            F1=("F1", "mean"),
            F1_Std=("F1", "std"),
            ROC_AUC=("ROC_AUC", "mean"),
            Precision=("Precision", "mean"),
            Recall=("Recall", "mean"),
            Accuracy=("Accuracy", "mean"),
            Average_Precision=("Average_Precision", "mean"),
            Update_Time=("Update_Time", "mean"),
        )
        .reset_index()
    )
    comparison = streams.pivot(index="Seed", columns="Model", values="F1")
    comparison["Gain_vs_Static"] = comparison["Online"] - comparison["Static"]
    comparison["Gain_vs_Retraining"] = comparison["Online"] - comparison["Full Retraining"]

    save_results(all_batches, "online_robustness_batches.csv")
    save_results(streams, "online_robustness_streams.csv")
    save_results(summary, "online_robustness_summary.csv")
    save_results(comparison.reset_index(), "online_robustness_comparison.csv")

    print("\n--- Robustness Summary ---")
    print(summary.round(6).to_string(index=False))
    print("\n--- Per-Stream F1 Comparison ---")
    print(comparison.round(4).to_string())
    print(
        "\nStreams improved over static:",
        (comparison["Gain_vs_Static"] > 0).sum(),
        "/",
        len(STREAM_SEEDS),
    )
    print(
        "Streams improved over retraining:",
        (comparison["Gain_vs_Retraining"] > 0).sum(),
        "/",
        len(STREAM_SEEDS),
    )


if __name__ == "__main__":
    run_robustness_experiments()
