## Start Here — Course Project

This repo contains the starter code and tests for the Foundations of AI project.

### Project Instructions

Please read the Phase 1 project guides before coding:

> /docs/Phase1_Instructions.md
>
> /docs/Phase1_FAQs.md

### Reproduce the experiments

Run the commands from the project root. The tested setup uses Windows, CPython
3.12.5 and uv. Install the pinned PyTorch build from its CUDA 12.8 index first.
The experiments run on CPU.

```powershell
uv venv --python 3.12.5 .venv
$python = ".\.venv\Scripts\python.exe"
uv pip install --python $python "torch==2.10.0+cu128" --index https://download.pytorch.org/whl/cu128
uv pip install --python $python -r requirements.txt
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

### Report figures

After generating the metrics, run the following command to create or refresh
all 12 figures without training any models.

```powershell
& $python -m phase2.visualizations
```

Each figure is saved under `results/figures/` as a vector PDF for LaTeX and
a 300 DPI PNG for preview. All generated outputs stay local.

| Figures | Data and interpretation |
| --- | --- |
| 01–02 | Grades and Pearson correlations from the 316 development students only. The heatmap uses the column names defined in `datasets/student.txt`. |
| 03–07 | Baselines, feature selection and neural networks. F1, precision and recall use a 0.50 cutoff. Error bars show one sample standard deviation across five folds. Stability is the mean Jaccard overlap across pairs of selected feature sets. |
| 08–09 | Three-model stacking workflow and mean validation scores for standalone models and ensembles. |
| 10–11 | Online learning across ten simulated streams. The workload counts training rows times passes per update, excluding initialization and including the last update. |
| 12 | Held-out F1 at 0.50 and at development-selected cutoffs, with correct and false warning counts for four example policies. |
