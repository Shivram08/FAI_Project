"""Compare the metrics, test decisions and rendered figures from two Phase 2 runs."""

import argparse
import csv
from hashlib import sha256
from math import isfinite
from pathlib import Path

from matplotlib.image import imread

from phase2.check_counts import check_test, flags, predictions, read

TIMINGS = {"Training_Time", "Inference_Time", "Update_Time"}


def matching_files(first, second, pattern, count):
    names = sorted(p.name for p in first.glob(pattern))
    if len(names) != count or names != sorted(p.name for p in second.glob(pattern)):
        raise ValueError(f"Expected {count} matching {pattern} files in {first} and {second}.")
    return names


def compare_metrics(first, second):
    for name in matching_files(first, second, "*.csv", 35):
        a, b = [read(folder, Path(name).stem) for folder in (first, second)]
        if not a or len(a) != len(b) or a[0].keys() != b[0].keys():
            raise ValueError(f"Different or empty tables for {name}")
        # Features tied on frequency can occur in a different order.
        if name == "feature_frequency.csv":
            for table in (a, b):
                table.sort(key=lambda r: (r["Method"], r["Features"], r["Feature"]))

        largest = 0.0
        changed = []
        for column in a[0]:
            if column in TIMINGS:
                continue
            for x, y in zip(a, b):
                if x[column] == y[column]:
                    continue
                # A text mismatch or a non-finite value fails the comparison.
                difference = abs(float(x[column]) - float(y[column]))
                if not isfinite(difference) or difference > 1e-12:
                    raise ValueError(f"Mismatch in {name}, column {column}")
                largest = max(largest, difference)
                if difference and column not in changed:
                    changed.append(column)
        yield name, len(a), largest, ", ".join(changed)


def compare_decisions(first, second):
    for folder in (first, second):
        check_test(folder)
    a, b = [predictions(folder, "final_test_predictions") for folder in (first, second)]
    if a.keys() != b.keys() or any(a[k]["at_risk"] != b[k]["at_risk"] for k in a):
        raise ValueError("The test students or labels differ.")
    for x, y in zip(read(first, "final_test_results"), read(second, "final_test_results")):
        model, policy = x["Model"], x["Policy"]
        if (model, policy) != (y["Model"], y["Policy"]) or float(x["Threshold"]) != float(y["Threshold"]):
            raise ValueError(f"Different decision rules for {model} ({policy})")
        threshold = float(x["Threshold"])
        changed = flags(a, model, threshold) ^ flags(b, model, threshold)
        if changed:
            raise ValueError(f"{len(changed)} decisions changed for {model} ({policy})")
        yield model, policy, threshold, len(a), len(changed), x["TP"], x["FP"], x["TN"], x["FN"]


def compare_figures(first, second):
    # Compare decoded pixels so PNG metadata and compression do not affect the result.
    for name in matching_files(first, second, "*.png", 12):
        images = [imread(folder / name) for folder in (first, second)]
        hashes = [sha256(image.tobytes()).hexdigest() for image in images]
        if images[0].shape != images[1].shape or hashes[0] != hashes[1]:
            raise ValueError(f"Pixels differ for {name}")
        height, width = images[0].shape[:2]
        yield name, width, height, *hashes


def save(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(header.split())
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("rerun", type=Path)
    args = parser.parse_args()
    if args.reference.resolve() == args.rerun.resolve():
        parser.error("Use two separate results directories.")
    a, b = args.reference / "metrics", args.rerun / "metrics"
    tables = list(compare_metrics(a, b))
    decisions = list(compare_decisions(a, b))
    figures = list(compare_figures(args.reference / "figures", args.rerun / "figures"))

    out = args.rerun / "verification"
    out.mkdir(exist_ok=True)
    save(out / "tables.csv", "File Rows Max_difference Changed_columns", tables)
    save(out / "policies.csv", "Model Policy Threshold Decisions Changed TP FP TN FN", decisions)
    save(out / "pixels.csv", "File Width Height Reference_SHA256 Rerun_SHA256", figures)
    print(f"Verified {len(tables)} tables, {sum(r[3] for r in decisions)} decisions and {len(figures)} PNGs.")


if __name__ == "__main__":
    main()
