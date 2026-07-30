"""Unit tests for taste_drug.associations using synthetic data."""

import pytest
from taste_drug import associations, synthetic


def test_fit_snp_association_linear():
    df = synthetic.full_synthetic_dataset(n_patients=500, phenotype="mpr", seed=42)
    df = df.dropna(subset=["mpr", "age", "sex"])
    snp = [c for c in df.columns if c.startswith("rs")][0]
    res = associations.fit_snp_association(
        df, outcome="mpr", snp_col=snp,
        covariates=["age", "sex"],
        scale_covariates=["age"],
    )
    assert "beta" in res
    assert "p_value" in res
    assert res["family"] == "linear"


def test_fit_snp_association_logistic():
    df = synthetic.full_synthetic_dataset(n_patients=300, phenotype="switch", seed=43)
    snp = [c for c in df.columns if c.startswith("rs")][0]
    res = associations.fit_snp_association(
        df, outcome="switch_to_b", snp_col=snp,
        covariates=["age", "sex"],
        scale_covariates=["age"],
    )
    assert res["family"] == "logistic"
    assert "OR" in res
    assert res["OR"] > 0


def test_stratified_association():
    df = synthetic.full_synthetic_dataset(n_patients=300, phenotype="switch", seed=44)
    snp = [c for c in df.columns if c.startswith("rs")][0]
    df["sex"] = df["sex"].astype(int)
    res = associations.stratified_association(
        df, outcome="switch_to_b", snp_col=snp,
        strata_col="sex", covariates=["age"],
    )
    assert not res.empty
    assert "stratum" in res.columns


def test_conditional_analysis():
    df = synthetic.full_synthetic_dataset(n_patients=300, phenotype="switch", seed=45)
    snps = [c for c in df.columns if c.startswith("rs")][:2]
    res = associations.conditional_analysis(
        df, outcome="switch_to_b",
        primary_snp=snps[0], conditional_snp=snps[1],
        covariates=["age", "sex"],
    )
    assert len(res) == 2
    assert "primary" in res["role"].values
