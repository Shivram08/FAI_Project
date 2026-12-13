# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame
    """

    if path is None:
        roots = [Path.cwd(), Path(__file__).resolve().parent.parent]
        names = [
            "student-mat-mini.csv",
            "datasets/student-mat-mini.csv",
            "datasets/student-mat.csv",
            "student-mat.csv",
        ]
        for name in names:
            for root in roots:
                candidate = root / name
                if candidate.is_file():
                    return pd.read_csv(candidate, sep=None, engine="python")
        raise FileNotFoundError(
            "Student dataset not found. Run scripts/generate_mini_dataset.py "
            "or provide the path to a CSV file."
        )
    return pd.read_csv(path, sep=None, engine="python")


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    """
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
    }


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.
    """
    return load_data().corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise
    """
    target = (df["G3"] < 10).astype(int)
    X = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore").copy()

    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns
    categorical_cols = X.columns.difference(numeric_cols, sort=False)


    for col in numeric_cols:
        values = X[col].astype(float)
        median = values.median() if values.notna().any() else 0.0
        values = values.fillna(median)
        minimum, maximum = values.min(), values.max()
        if maximum > minimum:
            X[col] = (values - minimum) / (maximum - minimum)
        else:
            X[col] = 0.0

    for col in categorical_cols:
        values = X[col].astype(object)
        mode = values.mode(dropna=True)
        fill_value = mode.iloc[0] if not mode.empty else "missing"
        X[col] = values.fillna(fill_value).astype(str)

    X = pd.get_dummies(X, columns=list(categorical_cols), dtype=float)
    X["at_risk"] = target
    return X

    


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------

def _normalize_missing_categories(X):
    """Convert pandas missing markers to np.nan for sklearn imputation."""
    values = np.asarray(X, dtype=object).copy()
    values[pd.isna(values)] = np.nan
    return values


def train_gb_pipeline(X_train=None, y_train=None):
    """Fit a preprocessing + Gradient Boosting pipeline on training data."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder

    if X_train is None and y_train is None:
        df = load_data()
        y_train = (df["G3"] < 10).astype(int)
        X_train = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")
    elif X_train is None or y_train is None:
        raise ValueError("Provide both X_train and y_train, or neither.")

    if isinstance(X_train, pd.DataFrame):
        # Select only allowed columns; the transformer drops the rest.
        features = X_train.drop(
            columns=["G1", "G2", "G3", "at_risk"], errors="ignore"
        )
        numeric_cols = features.select_dtypes(include=["number", "bool"]).columns.tolist()
        categorical_cols = features.columns.difference(numeric_cols, sort=False).tolist()
        # Integer-named DataFrame columns need positional selectors in sklearn.
        if not all(isinstance(c, str) for c in X_train.columns):
            numeric_cols = [X_train.columns.get_loc(c) for c in numeric_cols]
            categorical_cols = [X_train.columns.get_loc(c) for c in categorical_cols]
    else:
        # NumPy inputs are expected to already contain numeric features only.
        X_train = np.asarray(X_train, dtype=float)
        numeric_cols = list(range(X_train.shape[1]))
        categorical_cols = []

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", MinMaxScaler(clip=True)),
    ])

    categorical_pipeline = Pipeline([
        ("normalize_missing", FunctionTransformer(_normalize_missing_categories)),
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols),
    ], remainder="drop")

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(random_state=42)),
    ])
    model.fit(X_train, np.asarray(y_train).ravel())
    return model


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        self.max_depth = max_depth
        self.tree = None
        # A standalone tree uses every feature. The forest sets this value.
        self.max_features = None
        self._rng = np.random.default_rng(42)

    @staticmethod
    def _gini(y):
        """Gini impurity: 1 - sum(p_class ** 2)."""
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return 1.0 - np.sum(probabilities ** 2)

    def _best_split(self, X, y):
        """Find the feature and threshold with the largest impurity decrease (including zero-gain splits)."""
        n_samples, n_features = X.shape
        best_gain = -np.inf
        best_feature = None
        best_threshold = None
        parent_gini = self._gini(y)

        if self.max_features is None:
            features = np.arange(n_features)
        else:
            features = self._rng.choice(
                n_features, size=min(self.max_features, n_features), replace=False
            )

        # If all randomly selected features are constant, try the other features.
        # This avoids creating a leaf when a valid split exists elsewhere.
        other_features = np.setdiff1d(np.arange(n_features), features)
        for group in (features, other_features):
            for feature in group:
                values = np.unique(X[:, feature])
                thresholds = values[:-1] + (values[1:] - values[:-1]) / 2

                for threshold in thresholds:
                    left = X[:, feature] <= threshold
                    right = ~left
                    n_left = np.sum(left)
                    n_right = n_samples - n_left
                    if n_left == 0 or n_right == 0:
                        continue

                    weighted_gini = (
                        n_left * self._gini(y[left]) + n_right * self._gini(y[right])
                    ) / n_samples
                    gain = parent_gini - weighted_gini

                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_feature = int(feature)
                        best_threshold = float(threshold)

            if best_feature is not None:
                break

        return best_feature, best_threshold

    def _build_tree(self, X, y, depth):
        """Recursively split the data and store majority labels at leaves."""
        majority = Counter(y).most_common(1)[0][0]
        if (
            len(np.unique(y)) == 1
            or len(y) < 2
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return {"label": majority}

        feature, threshold = self._best_split(X, y)
        if feature is None:
            return {"label": majority}

        left = X[:, feature] <= threshold
        return {
            "feature": feature,
            "threshold": threshold,
            "left": self._build_tree(X[left], y[left], depth + 1),
            "right": self._build_tree(X[~left], y[~left], depth + 1),
        }

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        if X.ndim != 2 or X.shape[1] == 0 or len(X) == 0 or len(X) != len(y):
            raise ValueError("X and y must contain matching, nonempty training data.")
        self.tree = self._build_tree(X, y, depth=0)
        return self

    def _predict_one(self, row):
        node = self.tree
        while "label" not in node:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["label"]

    def predict(self, X):
        if self.tree is None:
            raise ValueError("Fit the DecisionTree before predicting.")
        X = np.asarray(X, dtype=float)
        return np.asarray([self._predict_one(row) for row in X])


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        if X.ndim != 2 or X.shape[1] == 0 or len(X) == 0 or len(X) != len(y):
            raise ValueError("X and y must contain matching, nonempty training data.")
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be positive.")

        rng = np.random.default_rng(self.random_state)
        self.trees = []
        self.classes_ = np.unique(y)
        n_samples, n_features = X.shape
        if self.sample_size is None:
            sample_size = n_samples
        elif isinstance(self.sample_size, (float, np.floating)) and 0 < self.sample_size <= 1:
            sample_size = max(1, int(n_samples * self.sample_size))
        else:
            sample_size = int(self.sample_size)
        if sample_size < 1:
            raise ValueError("sample_size must be positive.")

        for _ in range(self.n_estimators):
            # Bootstrap: sample rows WITH replacement for each tree.
            indices = rng.choice(n_samples, size=sample_size, replace=True)
            tree = DecisionTree(max_depth=self.max_depth)
            # Use a random subset of features at every split.
            tree.max_features = max(1, int(np.sqrt(n_features)))
            tree._rng = np.random.default_rng(rng.integers(0, 2**32))
            tree.fit(X[indices], y[indices])
            self.trees.append(tree)
        return self

    def _votes(self, X):
        if not self.trees:
            raise ValueError("Fit the RandomForest before predicting.")
        return np.asarray([tree.predict(X) for tree in self.trees])

    def predict(self, X):
        votes = self._votes(X)
        return np.asarray([
            Counter(row).most_common(1)[0][0] for row in votes.T
        ], dtype=self.classes_.dtype)

    def predict_proba(self, X):
        """Return the fraction of trees voting for each class (for ROC-AUC)."""
        votes = self._votes(X)
        return np.column_stack([
            np.mean(votes == label, axis=0) for label in self.classes_
        ])


def evaluate_models(path=None):
    """Evaluate both models on the same stratified validation split."""
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.model_selection import train_test_split

    df = load_data(path)
    y = (df["G3"] < 10).astype(int)
    X = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    gb = train_gb_pipeline(X_train, y_train)
    gb_predictions = gb.predict(X_val)
    gb_probabilities = gb.predict_proba(X_val)[:, 1]

    # Reuse the preprocessor fitted ONLY on training data to avoid leakage.
    preprocessor = gb.named_steps["preprocessor"]
    X_train_rf = preprocessor.transform(X_train)
    X_val_rf = preprocessor.transform(X_val)

    forest = RandomForest(n_estimators=50, max_depth=5, random_state=42)
    forest.fit(X_train_rf, y_train)
    rf_predictions = forest.predict(X_val_rf)
    rf_probabilities = forest.predict_proba(X_val_rf)[:, 1]

    return {
        "Gradient Boosting": {
            "F1": f1_score(y_val, gb_predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_val, gb_probabilities),
        },
        "Random Forest": {
            "F1": f1_score(y_val, rf_predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_val, rf_probabilities),
        },
    }


if __name__ == "__main__":
    for name, metrics in evaluate_models().items():
        print(f"{name}: F1 = {metrics['F1']:.3f}, ROC-AUC = {metrics['ROC-AUC']:.3f}")

