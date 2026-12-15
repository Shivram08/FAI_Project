## Start Here — Course Project

This repo contains the starter code and tests for the Foundations of AI project.

### Project Instructions

Please read the Phase 1 project guides before coding:

> /docs/Phase1_Instructions.md
>
> /docs/Phase1_Instructions_FAQs.md

### Install dependencies
We highly suggest using the same python verison/environment you used for pacman projects to avoid compatibility issues.

```bash
pip install -r requirements.txt
```

### To verify your work

```bash
pytest tests/test_phase1_public.py
```

---

**Current repository paths**

The Phase 1 FAQ is now [docs/Phase1_FAQs.md](docs/Phase1_FAQs.md). Run the Phase 1 tests with `pytest tests/test_phase_1.py`. For the pinned dependencies, follow the [Phase 2 setup](#run-phase-2) below.

# CS 5100 | Predicting mathematics course failure

This project predicts a final grade below 10/20 without using current-course grades. Phase 2 extends the [Phase 1 models](student_project/student_project.py) using all 395 students in [student-mat.csv](datasets/student-mat.csv).

[Project report (PDF)](results/report/report.pdf) · [Phase 1 instructions](docs/Phase1_Instructions.md) · [Phase 2 instructions](docs/CS5100%20Phase%202%20Instructions.md)

## Phase 2 files

| File | Purpose |
| --- | --- |
| [common.py](phase2/common.py) | Split the data, preprocess inputs and calculate metrics. |
| [baselines.py](phase2/baselines.py) | Evaluate the original tree models and logistic regression. |
| [feature_selection.py](phase2/feature_selection.py) | Compare mutual information, recursive elimination and L1 selection. |
| [neural_network.py](phase2/neural_network.py) | Test network architectures, regularization and class weights. |
| [stacking.py](phase2/stacking.py) | Compare stacking with voting. |
| [online_learning.py](phase2/online_learning.py) | Compare incremental updates, full retraining and a frozen model. |
| [analysis.py](phase2/analysis.py) | Summarize results across validation folds. |
| [final_evaluation.py](phase2/final_evaluation.py) | Check development cutoffs and F1, then score the 79 held-out students. |
| [visualizations.py](phase2/visualizations.py) | Generate the 12 report figures as PDFs and PNGs. |
| [check_counts.py](phase2/check_counts.py) | Check student-level predictions and model overlaps. |
| [report_analysis.py](phase2/report_analysis.py) | Analyze feature selection, ties and recall at 30 reviews. |
| [verify_reproduction.py](phase2/verify_reproduction.py) | Compare metrics, predictions and figures from two runs. |

## Run Phase 2

Tested on 64-bit Windows with Python 3.12.5 and uv 0.12.9. Package versions are pinned in [requirements.txt](requirements.txt) and [constraints-windows.txt](constraints-windows.txt).

Run from the repository root in PowerShell.

```powershell
uv venv --python 3.12.5 .venv
$python = ".\.venv\Scripts\python.exe"
uv pip install --python $python --no-deps "torch==2.10.0+cu128" --index https://download.pytorch.org/whl/cu128
uv pip install --python $python -r requirements.txt -c constraints-windows.txt
& $python -m pytest tests -q
$modules = "baselines", "feature_selection", "neural_network", "stacking",
           "online_learning", "analysis", "final_evaluation", "visualizations",
           "check_counts", "report_analysis"
foreach ($module in $modules) {
    & $python -m "phase2.$module"
    if ($LASTEXITCODE -ne 0) { throw "Failed module $module" }
}
```

Rerunning replaces generated files in `results/metrics/` and `results/figures/`. The cutoff and F1 tolerances are `1e-12` and `0.00015`. Table 8 uses `Update_Time` from `online_robustness_summary.csv` recorded on Windows on December 13, 2026.
