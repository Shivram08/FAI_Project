## Start Here — Course Project

This repo contains the starter code and tests for the Foundations of AI project.

### Project Instructions

Please read the Phase 1 project guides before coding:

> /docs/Phase1_Instructions.md
>
> /docs/Phase1_FAQs.md

### Reproduce the experiments

Run these PowerShell commands from the project root. The verified environment
used 64-bit Windows, CPython 3.12.5 and uv 0.12.9. `requirements.txt` pins
the packages used by the experiments, figures and tests. SciPy is pinned
explicitly because scikit-learn uses it for numerical computations.

| Component | Tested version |
| --- | --- |
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| SciPy | 1.18.1 |
| scikit-learn | 1.8.0 |
| PyTorch | 2.10.0+cu128 |
| Matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| pytest | 9.2.0 |

Install the PyTorch wheel from its CUDA 12.8 index first. The experiments run
on CPU. For the verified Windows setup, the second command uses
`constraints-windows.txt` to match the tested versions of indirect dependencies
only when the installer needs them.

```powershell
uv venv --python 3.12.5 .venv
$python = ".\.venv\Scripts\python.exe"
uv pip install --python $python --no-deps "torch==2.10.0+cu128" --index https://download.pytorch.org/whl/cu128
uv pip install --python $python -r requirements.txt -c constraints-windows.txt
uv pip check --python $python
& $python -m pytest tests -q
```

### Phase 2

Use the full mathematics dataset in `datasets/student-mat.csv`. The scripts
reserve 79 students for the final evaluation. The first five modules generate
the development results. Analysis reads their fold scores, and final evaluation
needs the ensemble predictions from stacking.

```powershell
foreach ($module in "baselines","feature_selection","neural_network","stacking","online_learning","analysis","final_evaluation") {
    & $python -m "phase2.$module"
    if ($LASTEXITCODE -ne 0) { throw "Failed module $module" }
}
```

This writes 35 CSVs to `results/metrics/`. Running the experiments again replaces
those files. Training and prediction times vary by machine.

### Verify the results

Before scoring the 79 held-out students, `phase2.final_evaluation` checks all
12 models against the original development cutoffs and out-of-fold F1 scores.
The search uses the first maximum on a grid from 0.05 to 0.95 in steps of 0.01.
The cutoff must match within `1e-12` and F1 within `0.00015` of the original
four-decimal score. A mismatch stops evaluation and names the model.

After the experiments finish, run the following check from the project root.
It reads the generated CSVs without refitting any models.

```powershell
& $python -m phase2.check_counts
& $python -m phase2.report_analysis
```

This prints the paired fold differences, model overlaps and stream comparisons.
It also reconstructs the confusion counts for all 26 decision rules from the
individual test predictions. For example, the forest with 42 mutual information
features at 0.15 should flag 20 failures and 18 passing students. To check a
different run, pass its metrics directory as the final argument.

The second command reads the project results and repeats the selector fits on
the original five training folds. It checks missing values, earlier grades
among students with a final zero, 25–25 forest votes, paired feature retention,
nonzero L1 weights and the exact expected Jaccard overlap of independent sets.

For the exploratory 30-slot comparison, the script ranks each fitted model's
test scores in descending order. It generates one uniform tie-break number
per student in prediction-file order with NumPy's default generator and seed
42. The same numbers resolve ties for every model. It also prints the minimum,
maximum and expected detections under uniform tie-breaking at the boundary.
The two constant controls provide no ranking. These comparisons leave the
original cutoffs, 26 policies and 35 experiment CSVs unchanged.

Table 8 uses mean update times from the December 13, 2026 post-refactor
Windows run, recorded in the `Update_Time` field of
`online_robustness_summary.csv` in seconds per stream. For the workload,
multiply `Training_Samples` by each policy's passes per update and sum over
all five batches, excluding initialization and including the last update.

In the Windows rerun, `final_thresholds.csv` and `final_test_results.csv`
matched the saved files exactly. Individual probabilities in
`final_test_predictions.csv` differed by at most `2.23e-16` from floating-point
rounding. All 2,054 decisions across 79 students and 26 policies matched.

### Report figures

After generating the metrics, run the following command to create or refresh
all 12 figures without training any models.

```powershell
& $python -m phase2.visualizations
```

Each figure is saved under `results/figures/` as a vector PDF for LaTeX and
a 300 DPI PNG for preview. All generated outputs stay local.

### Compare two runs

Keep the first run's `results` directory in a separate location. After a
second run, compare both sets of metrics and figures using the same plotting
code and environment. For example, if the first copy is in `../reference`,
run the following command from the second project root.

```powershell
& $python -m phase2.verify_reproduction ../reference/results results
```

The script checks 35 CSVs, excluding timings and allowing absolute numerical
differences up to `1e-12`. It checks the 26 cutoffs and 2,054 individual
decisions exactly and compares all 12 PNGs using decoded pixel values. The
second run's `results/verification/` directory receives `tables.csv`,
`policies.csv` and `pixels.csv`.

### Figure guide

| Figures | Data and interpretation |
| --- | --- |
| 01–02 | Grades and Pearson correlations from the 316 development students. The heatmap focuses on six predictors discussed in the paper. |
| 03–07 | Baselines, feature selection and neural networks. F1, precision and recall use a 0.50 cutoff. Error bars show one sample standard deviation across five folds. Stability is the mean Jaccard overlap across pairs of selected feature sets. |
| 08–09 | Three-model stacking workflow and mean validation scores for standalone models and ensembles. |
| 10–11 | Paired differences across ten simulated streams and batch scores for seed 42 alongside the mean trajectory. Figure 11 replaces the old efficiency plot, now covered by Table 8. |
| 12 | Held-out F1 and warning counts. The dashed lines mark the flag-everyone F1 and a hypothetical capacity of 30 reviews. |
