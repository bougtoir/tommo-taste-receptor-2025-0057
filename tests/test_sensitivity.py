"""Unit tests for taste_drug.sensitivity using synthetic data."""

import pytest
from taste_drug import sensitivity, synthetic
from taste_drug.phenotypes import classify_switch


def test_grid_phenotype_thresholds():
    df = synthetic.switching_records(n_patients=100, seed=22)
    grid = sensitivity.grid_phenotype_thresholds(
        df,
        phenotype_func=classify_switch,
        param_grid={"switch_threshold": [0.5, 0.7, 0.9], "min_prescriptions": [3, 5]},
    )
    assert not grid.empty
    assert "n" in grid.columns
    assert len(grid) == 6


def test_covariate_sensitivity():
    df = synthetic.full_synthetic_dataset(n_patients=200, phenotype="switch", seed=33)
    snp = [c for c in df.columns if c.startswith("rs")][0]
    sets = {
        "minimal": ["age", "sex"],
        "with_pcs": ["age", "sex"] + [f"PC{i}" for i in range(1, 6)],
    }
    res = sensitivity.covariate_sensitivity(
        df, outcome="switch_to_b", snp_col=snp,
        covariate_sets=sets, scale_covariates=["age"],
    )
    assert not res.empty
    assert "p_value" in res.columns


def test_negative_control_sensitivity():
    df = synthetic.full_synthetic_dataset(n_patients=200, phenotype="switch", seed=55)
    df["drug_class"] = "hypnotic"
    snp = [c for c in df.columns if c.startswith("rs")][0]
    res = sensitivity.negative_control_sensitivity(
        df, outcome="switch_to_b", snp_col=snp,
        negative_drugs=["hypnotic"], covariates=["age", "sex"],
    )
    assert not res.empty
    assert "drug_class" in res.columns
