"""Unit tests for taste_drug.ml using synthetic data."""

from taste_drug import ml, synthetic


def test_lasso_logistic():
    df = synthetic.full_synthetic_dataset(n_patients=300, phenotype="switch", seed=1)
    features = [c for c in df.columns if c.startswith("rs")] + ["age", "sex"]
    res = ml.lasso_screen(df, "switch_to_b", features, alphas=5, cv=3, random_state=0)
    assert res["model_type"] == "logistic"
    assert res["n"] > 0
    assert "selected" in res


def test_lasso_linear():
    df = synthetic.full_synthetic_dataset(n_patients=300, phenotype="mpr", seed=2)
    features = [c for c in df.columns if c.startswith("rs")] + ["age", "sex"]
    res = ml.lasso_screen(df, "mpr", features, alphas=5, cv=3, random_state=0)
    assert res["model_type"] == "linear"
    assert res["n"] > 0


def test_random_forest_importance():
    df = synthetic.full_synthetic_dataset(n_patients=300, phenotype="switch", seed=3)
    features = [c for c in df.columns if c.startswith("rs")] + ["age", "sex"]
    res = ml.random_forest_importance(df, "switch_to_b", features, n_estimators=50, random_state=0)
    assert res["model_type"] == "classification"
    assert not res["importances"].empty
    assert 0 <= res["importances"].sum() <= 1.01
