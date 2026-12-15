"""Create the Phase 2 report figures with python -m phase2.visualizations."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns

from phase2.common import DATA_PATH, FIGURES_DIR, RESULTS_DIR, load_full_dataset, split_data
from phase2.online_learning import INITIAL_EPOCHS, UPDATE_EPOCHS


NAVY = "#233F59"
SLATE = "#657F96"
GRAY = "#A4ACB4"
LIGHT = "#D4DCE2"
INK = "#1A1A1A"
METRICS = {"F1": NAVY, "Precision": GRAY, "Recall": SLATE, "ROC-AUC": LIGHT}
HATCHES = {"F1": "", "Precision": "///", "Recall": "", "ROC-AUC": ".."}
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


def compare_scores(ax, scores, errors=None):
    """Draw groups in the same order as the rows of the table."""
    y = np.arange(len(scores))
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
    ax.set_yticks(y, scores.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.legend(ncols=len(scores.columns), loc="lower left", bbox_to_anchor=(0, 1))
    ax.set_xlabel("Mean across five validation folds" + (" ± 1 SD" if errors is not None else ""))


def plot_data_distribution(y):
    # The grade is only used to describe the target on the development rows.
    grades = pd.read_csv(DATA_PATH, sep=";").loc[y.index, "G3"]
    counts = y.value_counts().reindex([1, 0])
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3), width_ratios=[1, 2])
    bars = left.bar(["At risk", "Passing"], counts, color=[NAVY, GRAY], width=0.63)
    left.bar_label(bars, labels=[f"{n} ({n/len(y):.1%})" for n in counts], padding=3)
    left.set(ylim=(0, counts.max() * 1.2), ylabel="Students", title="Development set")
    marks = np.arange(21)
    frequency = grades.value_counts().reindex(marks, fill_value=0)
    right.bar(marks, frequency, color=np.where(marks < 10, NAVY, GRAY))
    right.axvline(9.5, color=INK, ls="--", lw=1.2)
    right.set(xticks=marks[::2], xlabel="Final grade (G3)", title="Passing grade ≥ 10")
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
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.7), width_ratios=[1.25, 1])
    sns.heatmap(
        corr, mask=np.triu(np.ones_like(corr, dtype=bool)), ax=left, square=True,
        cmap="Blues", vmin=-0.7, vmax=0.7, linewidths=0.4,
        cbar_kws={"orientation": "horizontal", "shrink": 0.72, "pad": 0.04},
    )
    left.grid(False)
    left.set_title("Between predictors")
    left.tick_params(labelsize=10.5, pad=2)
    left.tick_params(axis="x", labelrotation=90)
    bars = right.barh(risk.index, risk, color=np.where(risk >= 0, NAVY, GRAY))
    right.bar_label(bars, fmt="%+.2f", padding=3, fontsize=9.5)
    right.axvline(0, color=INK, lw=0.9)
    right.set(title="With at-risk status", xlabel="Pearson correlation", xlim=(-0.27, 0.50))
    save(fig, "02_feature_correlations")


def plot_baselines():
    folds = read_results("baseline_fold_results").replace({"Model": {"Dummy": "Majority rule"}})
    folds = folds.rename(columns={"ROC_AUC": "ROC-AUC"})
    groups = folds.groupby("Model", sort=False)[list(METRICS)]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    compare_scores(ax, groups.mean(), groups.std())
    save(fig, "03_baselines")


def plot_feature_selection():
    results = read_results("feature_selection_ablation")
    baseline = read_results("baseline_summary").set_index("Model")
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.4))
    axes[1, 1].sharey(axes[1, 0])
    for col, model in enumerate(["Random Forest", "Gradient Boosting"]):
        subset = results[results["Reference"] == model]
        axes[0, col].set_title(model)
        for row, metric in enumerate(["F1", "ROC_AUC"]):
            ax = axes[row, col]
            for method, color, marker, style in [
                ("MI", NAVY, "o", "-"), ("RFE", SLATE, "s", "-."), ("L1", INK, "^", ":")
            ]:
                series = subset[subset["Method"] == method].sort_values("Features")
                ax.plot(series["Features"], series[metric], marker=marker, ls=style, color=color, label=method)
            ax.axhline(baseline.loc[model, metric], ls="--", lw=1.3, color=INK, label="All 56")
            ax.set(xticks=[14, 28, 42], ylabel="Mean " + metric.replace("_", "-"))
            ax.grid(False, axis="x")
            ax.grid(True, axis="y")
        axes[1, col].set_xlabel("Selected columns")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=4)
    save(fig, "04_feature_selection")


def plot_feature_stability():
    stability = read_results("feature_stability")
    scores = stability.pivot(index="Method", columns="Features", values="Mean_Jaccard")
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    sns.heatmap(
        scores.loc[["MI", "RFE", "L1"]], ax=ax, annot=True, fmt=".4f", linewidths=2,
        cmap="Blues", vmin=0, vmax=1, cbar=False, annot_kws={"size": 11},
    )
    for value in ax.texts:
        value.set_color("white" if float(value.get_text()) > 0.6 else "black")
    ax.set(xlabel="Selected columns", ylabel="", title="Mean Jaccard overlap across fold pairs")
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
    compare_scores(ax, scores.rename(index=labels))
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

    ax.text(5, 9.6, "Random forest     •     Gradient boosting     •     Logistic regression",
            ha="center", va="center", weight="bold", color=INK)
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
    ax.text(2.5, 0.8, "Repeat for all five outer folds.", color=INK, ha="center", va="center")
    save(fig, "08_stacking_architecture")


def plot_ensembles():
    scores = read_results("consolidated_results").set_index("Model")
    labels = {
        "Random Forest": "Random forest",
        "Gradient Boosting": "Gradient boosting",
        "Combined Shorter Weighted | All Features": "Regularized weighted MLP",
        "stacking": "Basic stack",
        "stacking_balanced": "Balanced stack",
        "stacking_nn_balanced": "Balanced stack + MLP",
        "stacking_fs42": "Balanced stack with feature selection",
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


def plot_online_efficiency():
    batches = read_results("online_robustness_batches")
    models = ["Static", "Online", "Full Retraining"]
    scores = read_results("online_robustness_summary").set_index("Model").loc[models, "F1"]
    # Each update uses one pass over the batch or a fresh fit on the full history.
    epochs = {"Static": 0, "Online": UPDATE_EPOCHS, "Full Retraining": INITIAL_EPOCHS}
    batches["Visits"] = batches["Training_Samples"] * batches["Model"].map(epochs)
    totals = batches.groupby(["Seed", "Model"])["Visits"].sum()
    workload = totals.groupby("Model").mean().loc[models]
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(8, 2.7))
    colors = [INK, NAVY, GRAY]
    bars = left.barh(models, scores, color=colors, height=0.6)
    left.bar_label(bars, fmt="%.4f", padding=3)
    left.set(title="Mean F1 across streams", xlim=(0, 0.5))
    left.invert_yaxis()
    bars = right.barh(models, workload, color=colors, height=0.6, linewidth=0)
    right.xaxis.set_major_formatter("{x:,.0f}")
    # Mark the endpoints so even the very short online bar is visible in print.
    right.scatter(workload, models, color=colors, s=28, clip_on=False, zorder=3)
    right.bar_label(bars, labels=[f"{n:,.0f}" for n in workload], padding=6)
    right.set(title="Example visits during updates", xlim=(0, workload.max() * 1.34))
    save(fig, "11_online_efficiency")


def plot_final_results():
    results = read_results("final_test_results")
    default = results[results["Policy"] == "Default"].set_index("Model")
    tuned = results[results["Policy"] == "Tuned"].set_index("Model")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5.2), width_ratios=[1.15, 1])
    y = np.arange(len(tuned))
    left.barh(y - 0.19, default.loc[tuned.index, "F1"], 0.35, color=LIGHT, edgecolor=SLATE, hatch="///", lw=0.4, label="Default (0.50)")
    left.barh(y + 0.19, tuned["F1"], 0.35, color=NAVY, label="Development cutoff")
    left.set(yticks=y, yticklabels=tuned.index, xlabel="Held-out F1", xlim=(0, 0.70))
    left.tick_params(axis="y", labelsize=11.5)
    left.invert_yaxis()
    left.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, fontsize=10,
                handlelength=1.4, columnspacing=1.0, borderaxespad=0.2)

    policies = pd.concat([
        default.loc[["Balanced Stacking"]],
        tuned.loc[["RF + MI-42", "RF + RFE-14", "Soft Voting"]],
    ])
    labels = [f"{name}\n({row.Threshold:.2f})" for name, row in policies.iterrows()]
    tp = right.barh(labels, policies["TP"], color=NAVY, label="Correct", height=0.48)
    fp = right.barh(labels, policies["FP"], left=policies["TP"], color=LIGHT, edgecolor=SLATE, linewidth=0.4, label="False", height=0.48)
    right.tick_params(axis="y", labelsize=11)
    right.bar_label(tp, label_type="center", color="white", weight="bold")
    right.bar_label(fp, label_type="center", color=INK, weight="bold")
    right.set_xlabel("Warnings on held-out students")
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
    plot_online_efficiency()
    plot_final_results()


if __name__ == "__main__":
    main()
