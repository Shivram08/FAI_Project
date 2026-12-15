"""Additional checks for the paper. Run after final_evaluation from the project root."""

from collections import Counter
from math import comb

import numpy as np
import pandas as pd

from phase2.common import (
    DATA_PATH, RESULTS_DIR, RANDOM_STATE, build_preprocessor, get_cv, load_full_dataset, split_data,
)
from phase2.feature_selection import l1_selector, mutual_information_selector, rfe_selector


def random_jaccard(k, total=56):
    """Average the Jaccard ratio over the possible intersections of two random k-sets."""
    return sum(
        (i / (2 * k - i)) * comb(k, i) * comb(total - k, k - i)
        for i in range(max(0, 2 * k - total), k + 1)
    ) / comb(total, k)


def check_inputs(X, y):
    raw = pd.read_csv(DATA_PATH, sep=";")
    print("Missing cells:", raw.isna().sum().sum())
    print("Distinct numeric values:", X.select_dtypes(include="number").nunique().to_dict())
    for file in ["baseline_oof_predictions", "final_test_predictions"]:
        scores = pd.read_csv(RESULTS_DIR / f"{file}.csv", index_col="Student_Index")
        grades = raw.loc[scores.index]
        zero = grades[grades.G3 == 0]
        tied = scores["Random Forest"] == 0.5
        print(file, "G3 zero / failures:", len(zero), "/", scores.at_risk.sum(),
              "positive G1 and G2:", ((zero.G1 > 0) & (zero.G2 > 0)).sum())
        print("Tied forest votes:", tied.sum(), "failures:", scores.loc[tied, "at_risk"].sum())

    selectors = {"MI": mutual_information_selector, "RFE": rfe_selector, "L1": l1_selector}
    pairs = {"education": {"Medu", "Fedu"}, "alcohol": {"Dalc", "Walc"}}
    for method, factory in selectors.items():
        counts = {pair: Counter() for pair in pairs}
        for fold, (train, _) in enumerate(get_cv().split(X, y), 1):
            prep = build_preprocessor(X.iloc[train])
            values = prep.fit_transform(X.iloc[train])
            names = prep.get_feature_names_out()
            selector = factory(14).fit(values, y.iloc[train])
            kept = set(names[selector.get_support()])
            for pair, columns in pairs.items():
                retained = sum("numeric__" + col in kept for col in columns)
                counts[pair][retained] += 1
            if method == "L1":
                model = factory(42).fit(values, y.iloc[train])
                weights = model.estimator_.coef_.ravel()
                zeros = np.flatnonzero(weights == 0)
                chosen = np.flatnonzero((weights == 0) & model.get_support())
                if not np.array_equal(chosen, zeros[:len(chosen)]):
                    raise ValueError("L1 zero-coefficient ties changed order.")
                print("Fold", fold, "nonzero:", np.count_nonzero(weights), "zeros in L1-42:", len(chosen))
        for pair, tally in counts.items():
            print(method, pair, "both / one / neither:", tally[2], tally[1], tally[0])


def review_budget(scores, k=30, seed=RANDOM_STATE):
    """Rank in file order using the same random tie breakers for all fitted models."""
    if not 1 <= k <= len(scores):
        raise ValueError("Review budget must be between one and the number of students.")
    y = scores["at_risk"].to_numpy()
    tie = np.random.default_rng(seed).random(len(y))
    models = scores.drop(columns=["Student_Index", "at_risk", "Dummy", "All Positive"])
    rows = []
    for name, column in models.items():
        s = column.to_numpy()
        top = np.lexsort((tie, -s))[:k]
        threshold = s[top[-1]]
        above, equal = s > threshold, s == threshold
        slots = k - above.sum()
        hits = y[top].sum()
        # Only the students tied at the boundary can change the number detected.
        fixed = y[above].sum()
        failures = y[equal].sum()
        rows.append({
            "Model": name, "Detected": hits, "Recall": hits / y.sum(),
            "Min": fixed + max(0, slots - (equal.sum() - failures)),
            "Max": fixed + min(slots, failures),
            "Expected": fixed + slots * failures / equal.sum(),
            "Tied": equal.sum(), "Slots": slots, "Failures_at_boundary": failures,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    X_dev, _, y_dev, _ = split_data(*load_full_dataset())
    check_inputs(X_dev, y_dev)
    print("Mean Jaccard for independent sets:", [random_jaccard(k) for k in (14, 28, 42)])
    test = pd.read_csv(RESULTS_DIR / "final_test_predictions.csv")
    print("30 review slots, seed 42")
    print(review_budget(test).round(4).to_string(index=False))
