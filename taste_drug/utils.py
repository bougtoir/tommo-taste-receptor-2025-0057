"""Shared utilities for scaling, validation, and small helper functions."""

from __future__ import annotations

import numpy as np
import pandas as pd


def standardize(series: pd.Series, fallback: float | None = None) -> pd.Series:
    """Return z-score of a Series, with optional fallback for zero std."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.std(ddof=0) == 0:
        return pd.Series(0.0, index=series.index, name=series.name)
    return (series - series.mean()) / series.std(ddof=0)


def safe_scale(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """In-place-ish standardization of selected columns (returns copy)."""
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = standardize(df[c])
    return df


def add_intercept(df: pd.DataFrame) -> pd.DataFrame:
    """Add an intercept column to a design matrix."""
    df = df.copy()
    df["intercept"] = 1.0
    cols = ["intercept"] + [c for c in df.columns if c != "intercept"]
    return df[cols]


def validate_columns(df: pd.DataFrame, required: list[str], context: str = "") -> None:
    """Raise ValueError if required columns are missing."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{context} missing required columns: {missing}")


def ensure_unique_id(df: pd.DataFrame, id_col: str) -> None:
    """Check that an ID column is unique."""
    if df[id_col].duplicated().any():
        raise ValueError(f"Duplicated values in identifier column '{id_col}'")


def weighted_bonferroni_threshold(
    n_tests: int,
    weights: np.ndarray | None = None,
    alpha: float = 5e-8,
) -> float:
    """Compute a weighted Bonferroni significance threshold.

    Parameters
    ----------
    n_tests : int
        Number of tests performed.
    weights : np.ndarray | None
        Optional array of non-negative weights summing to 1. If None, uniform.
    alpha : float
        Family-wise error rate (default 5e-8, genome-wide standard).

    Returns
    -------
    float
        The uniform or weighted Bonferroni threshold.
    """
    if weights is None:
        return alpha / n_tests
    weights = np.asarray(weights, dtype=float)
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("weights must sum to 1")
    return float(np.min(alpha * weights))


def format_ci(
    estimate: float,
    se: float,
    level: float = 0.95,
    z: float | None = None,
) -> tuple[float, float]:
    """Return (lower, upper) confidence interval for a normally distributed estimate."""
    if z is None:
        from scipy.stats import norm

        z = norm.ppf(1 - (1 - level) / 2)
    lower = estimate - z * se
    upper = estimate + z * se
    return lower, upper
