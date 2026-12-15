"""Check the comparisons in the Phase 2 report with the Python standard library.

From the project root, run python -m phase2.check_counts.
"""
import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import mean


def read(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def predictions(folder, name):
    rows = read(folder, name)
    students = {row["Student_Index"]: row for row in rows}
    if len(students) != len(rows):
        raise ValueError(f"Duplicate student in {name}")
    return students


def flags(students, model, cutoff=0.5):
    return {key for key, row in students.items() if float(row[model]) >= cutoff}


def overlap(students, first, second, label):
    print(label, "  failed, passed")
    for group, keys in [
        ("both", first & second),
        ("first only", first - second),
        ("second only", second - first),
        ("neither", students.keys() - (first | second)),
    ]:
        counts = Counter(students[k]["at_risk"] for k in keys)
        print(f"  {group:12} {counts['1']:3} {counts['0']:3}")


def check_development(folder):
    base = predictions(folder, "baseline_oof_predictions")
    stack = predictions(folder, "ensemble_oof_predictions")
    if len(base) != 316 or base.keys() != stack.keys():
        raise ValueError("Expected the same 316 development students in both files.")
    if any(base[k]["at_risk"] != stack[k]["at_risk"] for k in base):
        raise ValueError("Development labels differ between the baseline and ensemble files.")
    forest = flags(base, "Random Forest")
    boosting = flags(base, "Gradient Boosting")
    balanced = flags(stack, "stacking_balanced")
    overlap(base, forest, boosting, "Table 6. Forest / boosting")
    overlap(base, boosting, balanced, "Boosting / balanced stack")
    overlap(base, balanced, flags(stack, "stacking_nn_balanced"), "Balanced stack / with MLP")

    reference = {
        r["Fold"]: r for r in read(folder, "baseline_fold_results")
        if r["Model"] == "Gradient Boosting"
    }
    network = {
        r["Fold"]: r for r in read(folder, "nn_feature_selection_folds")
        if r["Configuration"] == "Combined Shorter Weighted" and r["Selection"] == "All Features"
    }
    if len(reference) != 5 or reference.keys() != network.keys():
        raise ValueError("Expected five matching folds for boosting and the MLP.")
    print("Table 4. Weighted MLP minus boosting by fold and mean")
    for metric in ("F1", "Recall", "Precision"):
        delta = [float(network[k][metric]) - float(reference[k][metric]) for k in sorted(network)]
        print(metric, [round(d, 4) for d in delta], round(mean(delta), 4))


def check_streams(folder):
    streams = read(folder, "online_robustness_comparison")
    if len(streams) != 10 or {int(r["Seed"]) for r in streams} != set(range(42, 52)):
        raise ValueError("Expected one stream per seed from 42 to 51.")
    for rival in ("Static", "Full Retraining"):
        delta = {int(r["Seed"]): float(r["Online"]) - float(r[rival]) for r in streams}
        wins = sum(d > 0 for d in delta.values())
        ties = sum(d == 0 for d in delta.values())
        print("Online vs", rival, "wins, ties, losses", wins, ties, len(delta) - wins - ties)
        print("Mean difference", round(mean(delta.values()), 4))
        print("Without seed 42", round(mean(v for k, v in delta.items() if k != 42), 4))


def check_test(folder):
    test = predictions(folder, "final_test_predictions")
    failed = {k for k, r in test.items() if r["at_risk"] == "1"}
    if len(test) != 79 or len(failed) != 26:
        raise ValueError("Expected 79 test students, including 26 failures.")
    cutoffs = {r["Model"]: float(r["Tuned_Threshold"]) for r in read(folder, "final_thresholds")}
    results = read(folder, "final_test_results")
    policies = {(name, "Default") for name in ["Dummy", "All Positive", *cutoffs]}
    policies.update((name, "Tuned") for name in cutoffs)
    if len(results) != 26 or {(r["Model"], r["Policy"]) for r in results} != policies:
        raise ValueError("Expected 14 default policies and 12 tuned policies.")
    for row in results:
        name = row["Model"]
        threshold = cutoffs[name] if row["Policy"] == "Tuned" else 0.5
        if float(row["Threshold"]) != threshold:
            raise ValueError(f"Threshold mismatch for {name} ({row['Policy']}).")
        flagged = flags(test, name, threshold)
        counts = {
            "TP": len(flagged & failed),
            "FP": len(flagged - failed),
            "TN": len(test.keys() - (flagged | failed)),
            "FN": len(failed - flagged),
        }
        for metric, count in counts.items():
            if count != int(row[metric]):
                raise ValueError(f"{name} ({row['Policy']}): {metric} is {count}, CSV says {row[metric]}.")
    print("Table 9. Checked all 26 policies against 79 predictions each.")
    stack = "Balanced Stacking"
    overlap(test, flags(test, stack), flags(test, stack, cutoffs[stack]), "Stack at 0.50 / tuned")
    a, b = "RF + RFE-14", "RF + MI-42"
    overlap(test, flags(test, a, cutoffs[a]), flags(test, b, cutoffs[b]), "Table 10. RFE / MI")


if __name__ == "__main__":
    metrics = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/metrics")
    check_development(metrics)
    check_streams(metrics)
    check_test(metrics)
