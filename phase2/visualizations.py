"""Create the Phase 2 report figures with python -m phase2.visualizations."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns

from phase2.common import DATA_PATH, FIGURES_DIR, RESULTS_DIR, load_full_dataset, split_data
from phase2.report_analysis import random_jaccard


NAVY = "#233F59"
SLATE = "#657F96"
GRAY = "#A4ACB4"
LIGHT = "#D4DCE2"
INK = "#1A1A1A"
METRICS = {"F1": NAVY, "Precision": GRAY, "Recall": SLATE, "ROC-AUC": LIGHT}
HATCHES = {"F1": "", "Precision": "///", "Recall": "", "ROC-AUC": ".."}
MODEL_LABELS = {
    "Dummy": "Majority rule", "Logistic Regression": "Logistic regression",
    "Random Forest": "Random forest", "Gradient Boosting": "Gradient boosting",
    "Regularized MLP": "Weighted MLP", "Regularized MLP + RFE-42": "Weighted MLP + RFE-42",
    "Balanced Stacking": "Balanced stack", "Balanced Stacking FS-42": "Balanced stack (FS-42)",
    "Soft Voting": "Soft voting",
}
PLOT_STYLE = {
    "figure.constrained_layout.use": True, "font.size": 11, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid.axis": "x",
    "axes.linewidth": 0.7, "grid.color": "#DDDDDD", "grid.linewidth": 0.6,
    "legend.frameon": False, "hatch.linewidth": 0.45,
    "pdf.fonttype": 42, "axes.axisbelow": True,
}


def read_results(name):
    path = RESULTS_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run the Phase 2 experiments listed in README.md.")
    return pd.read_csv(path)


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {name}")


def compare_scores(ax, scores, errors=None, gap_after=None):
    """Draw groups in the same order as the rows of the table."""
    y = np.arange(len(scores), dtype=float)
    if gap_after:
        y[gap_after:] += 0.4
    height = 0.78 / len(scores.columns)
    for i, metric in enumerate(scores):
        offset = (i - (len(scores.columns) - 1) / 2) * height
        bars = ax.barh(
            y + offset, scores[metric], height * 0.91, color=METRICS[metric], label=metric,
            hatch=HATCHES[metric], edgecolor=NAVY, linewidth=0.45,
            xerr=None if errors is None else errors[metric], ecolor=INK, capsize=2,
        )
        if errors is None:
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9.5)
        else:
            for pos, value in zip(y + offset, scores[metric]):
                ax.text(1.025, pos, f"{value:.4f}", va="center", fontsize=10)
    ax.set_yticks(y, scores.rename(index=MODEL_LABELS).index)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.18 if errors is not None else 1)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.legend(ncols=len(scores.columns), loc="lower left", bbox_to_anchor=(0, 1))
    ax.set_xlabel("Mean across five validation folds" + (" ± 1 SD" if errors is not None else ""))


def plot_data_distribution(y):
    # The grade is only used to describe the target on the development rows.
    grades = pd.read_csv(DATA_PATH, sep=";").loc[y.index, "G3"]
    counts = y.value_counts().reindex([1, 0])
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3), width_ratios=[1, 2])
    bars = left.bar(["Failed", "Passed"], counts, color=[NAVY, GRAY], width=0.63)
    left.bar_label(bars, labels=[f"{n} ({n/len(y):.1%})" for n in counts], padding=3)
    left.set(ylim=(0, counts.max() * 1.2), ylabel="Students", title="Development set")
    marks = np.arange(21)
    frequency = grades.value_counts().reindex(marks, fill_value=0)
    right.bar(marks, frequency, color=np.where(marks < 10, NAVY, GRAY))
    right.axvline(9.5, color=INK, ls="--", lw=1.2)
    right.set(xticks=marks[::2], xlabel="Final grade (G3)", ylabel="Students", title="Passing grade ≥ 10")
    for ax in (left, right):
        ax.grid(False, axis="x")
        ax.grid(True, axis="y")
    save(fig, "01_grade_distribution")


def plot_feature_correlations(X, y):
    numeric = X.select_dtypes(include="number")
    corr = numeric.corr()
    names = {
        "Medu": "Mother's education", "Fedu": "Father's education",
        "traveltime": "Travel time", "studytime": "Study time", "failures": "Prior failures",
        "famrel": "Family relationships", "freetime": "Free time", "goout": "Going out",
        "Dalc": "Weekday alcohol use", "Walc": "Weekend alcohol use",
        "health": "Health", "absences": "Absences", "age": "Age",
    }
    risk = numeric.corrwith(y).sort_values().rename(index=names)
    # Display the pairs discussed in the text, without empty diagonal margins.
    focus = ["Medu", "Fedu", "Dalc", "Walc", "failures", "absences"]
    pairs = corr.loc[focus, focus].rename(index=names, columns=names)
    mask = np.triu(np.ones_like(pairs, dtype=bool))
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.6), width_ratios=[1.15, 1])
    sns.heatmap(
        pairs.iloc[1:, :-1], mask=mask[1:, :-1], ax=left, square=True,
        cmap="RdBu_r", vmin=-0.7, vmax=0.7, center=0, linewidths=0.6,
        annot=True, fmt=".2f", annot_kws={"size": 10}, cbar=False,
    )
    left.grid(False)
    left.set_title("Between selected predictors")
    left.tick_params(axis="y", labelrotation=0, labelsize=10)
    plt.setp(left.get_xticklabels(), rotation=38, ha="right", rotation_mode="anchor", fontsize=10)
    bars = right.barh(risk.index, risk, color=np.where(risk >= 0, NAVY, GRAY))
    right.bar_label(bars, fmt="%+.2f", padding=3, fontsize=9.5)
    right.axvline(0, color=INK, lw=0.9)
    right.set(title="With failure (G3 < 10)", xlabel="Pearson correlation", xlim=(-0.27, 0.50))
    save(fig, "02_feature_correlations")


def plot_baselines():
    folds = read_results("baseline_fold_results")
    folds = folds.rename(columns={"ROC_AUC": "ROC-AUC"})
    groups = folds.groupby("Model", sort=False)[list(METRICS)]
    fig, ax = plt.subplots(figsize=(8, 4.9))
    compare_scores(ax, groups.mean(), groups.std())
    save(fig, "03_baselines")


def plot_feature_selection():
    results = read_results("feature_selection_ablation")
    baseline = read_results("baseline_summary").set_index("Model")
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.4))
    axes[1, 1].sharey(axes[1, 0])
    for col, model in enumerate(["Random Forest", "Gradient Boosting"]):
        subset = results[results["Reference"] == model]
        axes[0, col].set_title(MODEL_LABELS[model])
        for row, metric in enumerate(["F1", "ROC_AUC"]):
            ax = axes[row, col]
            for method, color, marker, style in [
                ("MI", NAVY, "o", "-"), ("RFE", SLATE, "s", "-."), ("L1", INK, "^", ":")
            ]:
                series = subset[subset["Method"] == method].sort_values("Features")
                ax.plot(series["Features"], series[metric], marker=marker, ls=style, color=color, label=method)
            ax.axhline(baseline.loc[model, metric], ls="-", lw=1, color=GRAY, label="All 56")
            ax.set(xticks=[14, 28, 42], ylabel="Mean " + metric.replace("_", "-"))
            ax.grid(False, axis="x")
            ax.grid(True, axis="y")
        axes[1, col].set_xlabel("Selected columns")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=4)
    save(fig, "04_feature_selection")


def plot_feature_stability():
    stability = read_results("feature_stability")
    scores = stability.pivot(index="Method", columns="Features", values="Mean_Jaccard")
    scores.loc["Random sets"] = [random_jaccard(k) for k in scores.columns]
    fig, ax = plt.subplots(figsize=(6.5, 2.95))
    sns.heatmap(
        scores.loc[["MI", "RFE", "L1", "Random sets"]], ax=ax, annot=True, fmt=".2f", linewidths=2,
        cmap="Blues", vmin=0, vmax=1, cbar=False, annot_kws={"size": 11},
    )
    for value in ax.texts:
        value.set_color("white" if float(value.get_text()) > 0.6 else "black")
    ax.set(xlabel="Selected columns", ylabel="")
    ax.tick_params(axis="y", labelrotation=0)
    save(fig, "05_feature_stability")


def plot_nn_architectures():
    folds = read_results("nn_architecture_folds").rename(columns={"ROC_AUC": "ROC-AUC"})
    layers = read_results("nn_architecture_results").set_index("Architecture")["Hidden_Layers"]
    folds["Layers"] = folds["Architecture"].map(layers).str.strip("(),").str.replace(", ", " → ")
    groups = folds.groupby("Layers", sort=False)[["F1", "ROC-AUC"]]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    compare_scores(ax, groups.mean(), groups.std())
    ax.set_ylabel("Hidden units")
    save(fig, "06_nn_architectures")


def plot_class_weighting():
    results = pd.concat([
        read_results("nn_regularization_results"),
        read_results("nn_class_weight_results"),
    ])
    labels = {
        "Shorter Training": "Unweighted",
        "Shorter Training Weighted": "Weighted",
        "Combined Shorter Training": "Regularized",
        "Combined Shorter Weighted": "Regularized + weighted",
    }
    scores = results.set_index("Configuration").loc[list(labels), ["F1", "Precision", "Recall"]]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    compare_scores(ax, scores.rename(index=labels), gap_after=2)
    save(fig, "07_class_weighting")


def plot_stacking_architecture():
    """Show how the three-model stack predicts one outer validation fold."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.set(xlim=(0, 10), ylim=(0, 10))
    ax.axis("off")

    def box(x, y, text, color, width=4.4):
        ax.add_patch(FancyBboxPatch(
            (x - width / 2, y - 0.69), width, 1.38, boxstyle="square,pad=0.04",
            fc="white", ec=color, lw=1.0,
        ))
        ax.text(x, y, text, ha="center", va="center", color=INK, fontsize=10.5)

    def arrow(start, end, color):
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": color, "lw": 1.4})

    ax.text(5, 9.6, "Base learners:  Random forest   •   Gradient boosting   •   Logistic regression",
            ha="center", va="center", weight="bold", color=INK, fontsize=10)
    box(2.5, 8, "Split outer training rows\ninto five inner folds", NAVY)
    box(2.5, 5.6, "Predict each inner fold using\nthe other four folds", NAVY)
    box(2.5, 3.2, "Fit logistic regression on\nout-of-fold scores and labels", NAVY)
    box(7.5, 8, "Refit the three base models on\nall outer training rows", SLATE)
    box(7.5, 5.6, "Score the unseen outer\nvalidation rows", SLATE)
    box(7.5, 3.2, "Apply the fitted logistic model\nto these three scores", SLATE)
    for x, color in [(2.5, NAVY), (7.5, SLATE)]:
        for y in [8, 5.6]:
            arrow((x, y - 0.73), (x, y - 1.67), color)
    arrow((4.74, 3.2), (5.26, 3.2), NAVY)
    arrow((7.5, 2.47), (7.5, 1.53), SLATE)
    box(7.5, 0.8, "Outer validation predictions", INK)
    save(fig, "08_stacking_architecture")


def plot_ensembles():
    scores = read_results("consolidated_results").set_index("Model")
    labels = {
        "Random Forest": "Random forest",
        "Gradient Boosting": "Gradient boosting",
        "Combined Shorter Weighted | All Features": "Weighted MLP",
        "stacking": "Basic stack",
        "stacking_balanced": "Balanced stack",
        "stacking_nn_balanced": "Balanced stack + MLP",
        "stacking_fs42": "Balanced stack (FS-42)",
        "Soft Voting": "Soft voting",
        "Weighted Voting": "Weighted voting",
    }
    selected = scores.loc[list(labels), ["F1", "ROC_AUC"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    compare_scores(ax, selected.rename(index=labels, columns={"ROC_AUC": "ROC-AUC"}))
    save(fig, "09_ensembles")


def plot_online_streams():
    streams = read_results("online_robustness_comparison").set_index("Seed")
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharex=True, sharey=True)
    for ax, baseline in zip(axes, ["Static", "Full Retraining"]):
        gain = streams["Online"] - streams[baseline]
        bars = ax.barh(streams.index, gain, color=np.where(gain >= 0, NAVY, GRAY), height=0.65)
        ax.bar_label(bars, labels=[f"{v:+.3f}" if v else "Tie" for v in gain], padding=3, fontsize=9.5)
        ax.axvline(0, color=INK, lw=1)
        ax.set(title=f"Online minus {baseline.lower()}", xlabel="Change in mean batch F1")
        ax.margins(x=0.27)
    axes[0].set(yticks=streams.index, ylabel="Stream seed")
    axes[0].invert_yaxis()
    save(fig, "10_online_streams")


def plot_online_batches():
    """Place seed 42 beside the average trajectory to show sensitivity to batch order."""
    batches = read_results("online_robustness_batches")
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.85), sharey=True)
    for ax, frame, title in zip(axes, [batches[batches.Seed == 42], batches],
                                ["Seed 42", "Mean over ten streams"]):
        scores = frame.pivot_table(index="Batch", columns="Model", values="F1")
        for model, marker, style, color in [
            ("Static", "s", "--", SLATE), ("Online", "o", "-", NAVY),
            ("Full Retraining", "^", ":", INK),
        ]:
            ax.plot(scores.index, scores[model], marker=marker, ls=style, color=color,
                    label=model.replace("Retraining", "retraining"), markersize=5)
        ax.set(title=title, xlabel="Incoming batch", xticks=scores.index, ylim=(0, 0.65))
        ax.grid(False, axis="x")
        ax.grid(True, axis="y")
    axes[0].set_ylabel("F1 before updating")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    save(fig, "11_online_batches")


def plot_final_results():
    results = read_results("final_test_results")
    default = results[results["Policy"] == "Default"].set_index("Model")
    tuned = results[results["Policy"] == "Tuned"].set_index("Model")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5.65), width_ratios=[1.45, 1])
    y = np.arange(len(tuned))
    left.barh(y - 0.19, default.loc[tuned.index, "F1"], 0.35, color=LIGHT, edgecolor=SLATE, hatch="///", lw=0.4, label="Default (0.50)")
    left.barh(y + 0.19, tuned["F1"], 0.35, color=NAVY, label="Development cutoff")
    left.set(yticks=y, yticklabels=tuned.rename(index=MODEL_LABELS).index, xlabel="Held-out F1", xlim=(0, 0.82))
    left.set_xticks(np.arange(0, 0.71, 0.1))
    reference = default.loc["All Positive", "F1"]
    left.axvline(reference, ls="--", lw=1.3, color=INK)
    left.set_title(f"Flag everyone at {reference:.4f} (dashed)", fontsize=11, pad=23)
    for pos, name in enumerate(tuned.index):
        for shift, frame in [(-0.19, default), (0.19, tuned)]:
            left.text(0.81, pos + shift, f"{frame.loc[name, 'F1']:.3f}",
                      fontsize=10, ha="right", va="center")
    left.tick_params(axis="y", labelsize=11)
    left.invert_yaxis()
    left.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, fontsize=10,
                handlelength=1.4, columnspacing=1.0, borderaxespad=0.2)

    policies = pd.concat([
        default.loc[["Balanced Stacking"]],
        tuned.loc[["RF + MI-42", "RF + RFE-14", "Soft Voting"]],
    ])
    labels = [f"{MODEL_LABELS.get(name, name)}\n({row.Threshold:.2f})" for name, row in policies.iterrows()]
    tp = right.barh(labels, policies["TP"], color=NAVY, label="Correct", height=0.48)
    fp = right.barh(labels, policies["FP"], left=policies["TP"], color=LIGHT, edgecolor=SLATE, linewidth=0.4, label="False", height=0.48)
    right.tick_params(axis="y", labelsize=11)
    right.bar_label(tp, label_type="center", color="white", weight="bold")
    right.bar_label(fp, label_type="center", color=INK, weight="bold",
                    bbox={"facecolor": LIGHT, "edgecolor": "none", "pad": 1.5})
    right.axvline(30, color=INK, ls="--", lw=1.25)
    right.set_title("30 review slots (dashed)", fontsize=11, pad=23)
    right.set_xlabel("Students flagged")
    right.invert_yaxis()
    right.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, fontsize=10)
    save(fig, "12_final_results")


def main():
    plt.switch_backend("Agg")
    sns.set_theme(style="whitegrid", font="DejaVu Serif", rc=PLOT_STYLE)
    X_dev, _, y_dev, _ = split_data(*load_full_dataset())
    plot_data_distribution(y_dev)
    plot_feature_correlations(X_dev, y_dev)
    plot_baselines()
    plot_feature_selection()
    plot_feature_stability()
    plot_nn_architectures()
    plot_class_weighting()
    plot_stacking_architecture()
    plot_ensembles()
    plot_online_streams()
    plot_online_batches()
    plot_final_results()


if __name__ == "__main__":
    main()
