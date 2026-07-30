"""Unit tests for taste_drug.surveys using synthetic data."""

import pytest
from taste_drug import surveys, synthetic


def test_classify_survey_change():
    b, f = synthetic.survey_records(n_patients=100, seed=10)
    res = surveys.classify_survey_change(b, f)
    assert not res.empty
    assert "change_category" in res.columns
    assert set(res["change_category"].unique()).issubset(
        {"started", "stopped", "continued", "switched", "dose_changed",
         "frequency_changed", "unchanged"}
    )


def test_build_outcome_table():
    b, f = synthetic.survey_records(n_patients=100, seed=11)
    merged = surveys.classify_survey_change(b, f)
    prefixes = sorted(merged["atc_prefix"].unique().tolist())
    out = surveys.build_outcome_table(merged, atc_prefixes=prefixes, collapse=False)
    assert "patient_id" in out.columns
    assert "any_change" in out.columns
    for p in prefixes:
        assert f"change_{p}" in out.columns
