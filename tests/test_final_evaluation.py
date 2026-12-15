import numpy as np
import pandas as pd
import pytest

from phase2 import final_evaluation


@pytest.fixture
def development(tmp_path, monkeypatch):
    # Both 0.21 and 0.22 give perfect F1. The first maximum is 0.21.
    X = pd.DataFrame({"x": [0, 1]})
    y = pd.Series([0, 1])
    scores = np.array([0.205, 0.90])
    pd.DataFrame({"Student_Index": X.index, "at_risk": y, "stack": scores}).to_csv(
        tmp_path / "ensemble_oof_predictions.csv", index=False
    )
    monkeypatch.setattr(final_evaluation, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(final_evaluation, "cross_validate_model", lambda *a, **kw: (None, scores))
    monkeypatch.setattr(final_evaluation, "ENSEMBLES", [("Stack", "stack", 0.21, 1.0)])
    monkeypatch.setattr(final_evaluation, "save_results", lambda data, name: None)
    return X, y


def test_first_maximum_matches_despite_grid_roundoff(development):
    specs = [("Base", None, None, 0.21, 1.0)]
    cutoffs = final_evaluation.freeze_thresholds(*development, specs)
    assert cutoffs == pytest.approx({"Base": 0.21, "Stack": 0.21})


def test_changed_cutoff_with_same_f1_is_rejected(development):
    specs = [("Base", None, None, 0.22, 1.0)]
    with pytest.raises(ValueError, match="threshold mismatch for Base"):
        final_evaluation.freeze_thresholds(*development, specs)


def test_ensemble_cutoff_is_also_checked(development, monkeypatch):
    monkeypatch.setattr(final_evaluation, "ENSEMBLES", [("Stack", "stack", 0.22, 1.0)])
    with pytest.raises(ValueError, match="threshold mismatch for Stack"):
        final_evaluation.freeze_thresholds(*development, [])


def test_matching_cutoff_does_not_mask_changed_f1(development):
    specs = [("Base", None, None, 0.21, 0.9)]
    with pytest.raises(ValueError, match="F1 mismatch for Base"):
        final_evaluation.freeze_thresholds(*development, specs)
