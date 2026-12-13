import numpy as np
import torch
from torch import nn

from phase2.common import RANDOM_STATE
import pandas as pd

from phase2.feature_selection import (
    mutual_information_selector,
    rfe_selector
)

from phase2.common import (
    load_full_dataset,
    split_data,
    cross_validate_model,
    optimize_threshold,
    compute_metrics,
    save_results
)

class MLPClassifier:
    def __init__(
        self,
        hidden_layers=(32, 16),
        learning_rate=0.001,
        epochs=60,
        batch_size=32,
        random_state=RANDOM_STATE,
        dropout=0.0,
        weight_decay=0.0,
        class_weight=False
    ):
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.class_weight = class_weight
        self.model = None
        self.loss_history = []

    def build_model(self, input_dim):
        layers = []
        previous_dim = input_dim

        for units in self.hidden_layers:
            layers.append(nn.Linear(previous_dim, units))
            layers.append(nn.ReLU())

            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))

            previous_dim = units

        layers.append(nn.Linear(previous_dim, 1))

        return nn.Sequential(*layers)

    def fit(self, X, y):
        torch.manual_seed(self.random_state)

        X = torch.tensor(np.asarray(X), dtype=torch.float32)
        y = torch.tensor(
            np.asarray(y), dtype=torch.float32
        ).reshape(-1, 1)

        self.model = self.build_model(X.shape[1])
        self.loss_history = []

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

        if self.class_weight:
            positives = y.sum().item()
            negatives = len(y) - positives

            pos_weight = torch.tensor([
                negatives / max(positives, 1)
            ], dtype=torch.float32)

            criterion = nn.BCEWithLogitsLoss(
                pos_weight=pos_weight
            )
        else:
            criterion = nn.BCEWithLogitsLoss()
        self.model.train()

        for epoch in range(self.epochs):
            indices = torch.randperm(len(X))
            epoch_loss = 0.0

            for start in range(0, len(X), self.batch_size):
                batch = indices[start:start + self.batch_size]

                optimizer.zero_grad()

                logits = self.model(X[batch])
                loss = criterion(logits, y[batch])

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * len(batch)

            self.loss_history.append(epoch_loss / len(X))

        return self

    def predict_proba(self, X):
        self.model.eval()

        X = torch.tensor(np.asarray(X), dtype=torch.float32)

        with torch.no_grad():
            probabilities = torch.sigmoid(
                self.model(X)
            ).numpy().ravel()

        return np.column_stack([
            1 - probabilities,
            probabilities
        ])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

def run_architecture_experiments():
    X, y = load_full_dataset()
    X_dev, _, y_dev, _ = split_data(X, y)

    architectures = {
        "Shallow": (16,),
        "Small": (16, 8),
        "Medium": (32, 16),
        "Deep": (64, 32, 16)
    }

    results = []
    all_folds = []

    for name, layers in architectures.items():
        print(f"Evaluating {name}: {layers}...")

        folds, oof = cross_validate_model(
            lambda: MLPClassifier(hidden_layers=layers),
            X_dev,
            y_dev
        )

        threshold, _ = optimize_threshold(y_dev, oof)
        tuned = compute_metrics(y_dev, oof, threshold)

        results.append({
            "Architecture": name,
            "Hidden_Layers": str(layers),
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

        folds.insert(0, "Architecture", name)
        all_folds.append(folds)

    results_df = pd.DataFrame(results)

    save_results(results_df, "nn_architecture_results.csv")

    save_results(
        pd.concat(all_folds, ignore_index=True),
        "nn_architecture_folds.csv"
    )

    print("\n--- Architecture Comparison ---")
    print(results_df.round(4).to_string(index=False))


def run_regularization_experiments(
    configurations=None,
    filename="nn_regularization"
):
    X, y = load_full_dataset()
    X_dev, _, y_dev, _ = split_data(X, y)

    if configurations is None:
        configurations = {
            "Baseline": {},
            "Dropout": {"dropout": 0.2},
            "L2": {"weight_decay": 0.001},
            "Combined": {
                "dropout": 0.2,
                "weight_decay": 0.001
            },
            "Shorter Training": {"epochs": 20}
        }

    results = []
    all_folds = []

    for name, config in configurations.items():
        print(f"Evaluating {name}...")

        folds, oof = cross_validate_model(
            lambda: MLPClassifier(**config),
            X_dev,
            y_dev
        )

        threshold, _ = optimize_threshold(y_dev, oof)
        tuned = compute_metrics(y_dev, oof, threshold)

        results.append({
            "Configuration": name,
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

        folds.insert(0, "Configuration", name)
        all_folds.append(folds)

    results_df = pd.DataFrame(results)

    save_results(results_df, f"{filename}_results.csv")

    save_results(
        pd.concat(all_folds, ignore_index=True),
        f"{filename}_folds.csv"
    )

    print("\n--- Regularization Comparison ---")
    print(results_df.round(4).to_string(index=False))

def run_class_weight_experiments():
    configurations = {
        "Baseline Weighted": {
            "class_weight": True
        },
        "Combined Weighted": {
            "class_weight": True,
            "dropout": 0.2,
            "weight_decay": 0.001
        },
        "Shorter Training Weighted": {
            "class_weight": True,
            "epochs": 20
        },
        "Combined Shorter Training": {
            "dropout": 0.2,
            "weight_decay": 0.001,
            "epochs": 20
        },
        "Combined Shorter Weighted": {
            "class_weight": True,
            "dropout": 0.2,
            "weight_decay": 0.001,
            "epochs": 20
        }
    }

    run_regularization_experiments(
        configurations,
        filename="nn_class_weight"
    )


def run_nn_feature_selection():
    X, y = load_full_dataset()
    X_dev, _, y_dev, _ = split_data(X, y)

    configurations = {
        "Shorter Weighted": {
            "epochs": 20,
            "class_weight": True
        },
        "Combined Shorter Weighted": {
            "epochs": 20,
            "class_weight": True,
            "dropout": 0.2,
            "weight_decay": 0.001
        }
    }

    selectors = {
        "All Features": None,
        "MI-14": lambda: mutual_information_selector(14),
        "MI-42": lambda: mutual_information_selector(42),
        "RFE-42": lambda: rfe_selector(42)
    }

    results = []
    all_folds = []

    for name, config in configurations.items():
        for selection_name, selector in selectors.items():

            print(f"Evaluating {name} + {selection_name}...")

            folds, oof = cross_validate_model(
                lambda: MLPClassifier(**config),
                X_dev,
                y_dev,
                selector_factory=selector
            )

            threshold, _ = optimize_threshold(y_dev, oof)
            tuned = compute_metrics(y_dev, oof, threshold)

            results.append({
                "Configuration": name,
                "Selection": selection_name,
                "Features": folds["Features"].mean(),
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

            folds.insert(0, "Configuration", name)
            folds.insert(1, "Selection", selection_name)

            all_folds.append(folds)

    results_df = pd.DataFrame(results)

    save_results(results_df, "nn_feature_selection_results.csv")

    save_results(
        pd.concat(all_folds, ignore_index=True),
        "nn_feature_selection_folds.csv"
    )

    print("\n--- Neural Network Feature Selection ---")
    print(results_df.round(4).to_string(index=False))

if __name__ == "__main__":
    run_architecture_experiments()
    run_regularization_experiments()
    run_class_weight_experiments()
    run_nn_feature_selection()