"""Unit tests for taste_drug.causal using synthetic data."""

import numpy as np
import pytest
from taste_drug import causal, synthetic


def test_propensity_score():
    df = synthetic.full_synthetic_dataset(n_patients=300, phenotype="switch", seed=10)
    ps, model = causal.propensity_score(df, "switch_to_b", ["age", "sex"])
    assert len(ps) == len(df)
    assert ps.between(0, 1).all()


def test_match_pairs():
    df = synthetic.full_synthetic_dataset(n_patients=300, phenotype="switch", seed=11)
    ps, _ = causal.propensity_score(df, "switch_to_b", ["age", "sex"])
    df["ps"] = ps
    matched = causal.match_pairs(df, "switch_to_b", score_col="ps", caliper=0.5)
    assert not matched.empty
    assert "matched_id" in matched.columns
    assert matched["switch_to_b"].nunique() == 2


def test_iptw_weights():
    df = synthetic.full_synthetic_dataset(n_patients=300, phenotype="switch", seed=12)
    ps, _ = causal.propensity_score(df, "switch_to_b", ["age", "sex"])
    df["ps"] = ps
    w = causal.iptw_weights(df, "switch_to_b", score_col="ps", stabilize=True, trim=0.05)
    assert len(w) == len(df)
    assert np.isfinite(w).all()


def test_estimate_treatment_effect_weighted():
    df = synthetic.full_synthetic_dataset(n_patients=300, phenotype="switch", seed=13)
    ps, _ = causal.propensity_score(df, "switch_to_b", ["age", "sex"])
    df["ps"] = ps
    df["iptw"] = causal.iptw_weights(df, "switch_to_b", score_col="ps")
    res = causal.estimate_treatment_effect(
        df, "switch_to_b", "age", covariates=["sex"], weight_col="iptw"
    )
    assert "treatment_effect" in res
    assert "p_value" in res


def test_iv_2sls():
    df = synthetic.full_synthetic_dataset(n_patients=500, phenotype="switch", seed=14)
    res = causal.iv_2sls(
        df, outcome_col="switch_to_b", endog_col="rs6488335",
        instrument_col="rs2599404", covariates=["age", "sex"]
    )
    assert "beta_iv" in res
    assert "se" in res
    assert "first_stage_f" in res


def test_wald_ratio():
    res = causal.wald_ratio(beta_yz=0.2, se_yz=0.05, beta_xz=0.15, se_xz=0.04)
    assert np.isclose(res["beta_iv"], 0.2 / 0.15)
    assert res["se"] > 0


def test_ivw_meta():
    res = causal.ivw_meta(
        beta_yz=np.array([0.2, 0.1]),
        se_yz=np.array([0.05, 0.04]),
        beta_xz=np.array([0.15, 0.12]),
        se_xz=np.array([0.04, 0.03]),
    )
    assert res["n_snps"] == 2
    assert res["p_value"] >= 0
