"""Unit tests for taste_drug.phenotypes using synthetic data."""

import pandas as pd
import pytest
from taste_drug import phenotypes, synthetic


def test_compute_mpr_basic():
    df = synthetic.prescription_records(n_patients=200, seed=123)
    res = phenotypes.compute_mpr(df, min_obs_days=180)
    assert not res.empty
    assert "patient_id" in res.columns
    assert "mpr" in res.columns
    assert res["mpr"].between(0, 1.1).all()


def test_mpr_excludes_overbuying():
    df = synthetic.prescription_records(n_patients=50, seed=456)
    # manual overbuyer
    df.loc[0, "n_packages"] = 100
    res = phenotypes.compute_mpr(df)
    assert not res[res["patient_id"] == df.loc[0, "patient_id"]]["mpr"].gt(1.1).any()


def test_compute_persistence():
    df = synthetic.prescription_records(n_patients=50, seed=789)
    res = phenotypes.compute_persistence(df, observation_end="2021-01-01")
    assert not res.empty
    assert "persistent" in res.columns
    assert set(res["persistent"].unique()).issubset({0, 1})


def test_classify_switch():
    df = synthetic.switching_records(n_patients=100, switch_prob=0.3, seed=321)
    res = phenotypes.classify_switch(df)
    assert not res.empty
    assert "switch_to_b" in res.columns
    assert res["switch_to_b"].isin([0, 1]).all()
    switch_rate = res["switch_to_b"].mean()
    assert 0.1 < switch_rate < 0.6


def test_classify_switch_threshold_sensitivity():
    df = synthetic.switching_records(n_patients=200, switch_prob=0.4, seed=654)
    res_50 = phenotypes.classify_switch(df, switch_threshold=0.5)
    res_90 = phenotypes.classify_switch(df, switch_threshold=0.9)
    assert res_90["switch_to_b"].sum() <= res_50["switch_to_b"].sum()
