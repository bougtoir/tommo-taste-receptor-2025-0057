"""Candidate-gene association tests for prescription phenotypes.

Provides additive SNP/PRS association with logistic or linear regression,
with optional covariate scaling and sex-stratified analyses.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tools import add_constant

from .utils import standardize, format_ci, validate_columns


def _prepare_data(
    df: pd.DataFrame,
    outcome: str,
    snp_col: str,
    covariates: list[str] | None = None,
    scale_covariates: list[str] | None = None,
    min_counts: int = 5,
) -> pd.DataFrame:
    """Prepare and validate a data frame for association testing."""
    required = [outcome, snp_col]
    if covariates:
        required.extend(covariates)
    validate_columns(df, required, context="association test")

    data = df[required].copy()
    data = data.replace([np.inf, -np.inf], np.nan)

    # scale selected continuous covariates
    if scale_covariates:
        for c in scale_covariates:
            if c in data.columns:
                data[c] = standardize(data[c])

    # genotype should be numeric additive 0/1/2
    data[snp_col] = pd.to_numeric(data[snp_col], errors="coerce")
    data = data.dropna()

    if len(data) < min_counts:
        raise ValueError(f"Too few observations after dropping NA (n={len(data)})")

    # require at least 5 observations in each genotype and both outcome levels for binary
    if data[outcome].nunique() == 2:
        if data[outcome].value_counts().min() < min_counts:
            raise ValueError("Outcome has too few cases/controls")
        # Genotype-group size check only for discrete predictors (0/1/2 dosage)
        if data[snp_col].nunique() <= 5:
            if not (data.groupby(snp_col).size() >= min_counts).all():
                raise ValueError(f"Some genotype groups have fewer than {min_counts} observations")

    return data


def fit_snp_association(
    df: pd.DataFrame,
    outcome: str,
    snp_col: str,
    covariates: list[str] | None = None,
    scale_covariates: list[str] | None = None,
    family: str = "auto",
    min_counts: int = 5,
) -> dict:
    """Fit a single-SNP association model.

    Parameters
    ----------
    df : pd.DataFrame
        Data frame containing outcome, genotype, and covariates.
    outcome : str
        Outcome column name. If binary (0/1), logistic regression is used unless
        ``family`` is explicitly set to "linear".
    snp_col : str
        Additive genotype column (0/1/2 copies of the effect allele).
    covariates : list[str] | None
        Additional covariate column names.
    scale_covariates : list[str] | None
        Continuous covariates to standardize before fitting.
    family : str
        "auto" | "linear" | "logistic".
    min_counts : int
        Minimum observations required per group.

    Returns
    -------
    dict
        estimate, se, p_value, OR, ci_lower, ci_upper, n, model summary.
    """
    data = _prepare_data(df, outcome, snp_col, covariates, scale_covariates, min_counts)

    y = data[outcome]
    is_binary = bool(y.nunique() == 2 and sorted(y.unique()) == [0, 1])
    if family == "auto":
        family = "logistic" if is_binary else "linear"

    X_cols = [snp_col] + (covariates or [])
    X = data[X_cols].copy()
    X = add_constant(X, has_constant="add")

    if family == "logistic":
        model = sm.Logit(y, X).fit(disp=0)
        params = model.params
        ses = model.bse
        pvals = model.pvalues
        ci = model.conf_int(alpha=0.05)
        or_ = np.exp(params[snp_col])
        ci_lower = np.exp(ci.loc[snp_col, 0])
        ci_upper = np.exp(ci.loc[snp_col, 1])
        beta = params[snp_col]
        se = ses[snp_col]
        p = pvals[snp_col]
    else:
        model = sm.OLS(y, X).fit()
        beta = model.params[snp_col]
        se = model.bse[snp_col]
        p = model.pvalues[snp_col]
        or_ = np.nan
        ci_lower, ci_upper = format_ci(beta, se)

    return {
        "outcome": outcome,
        "snp": snp_col,
        "n": int(len(data)),
        "beta": float(beta),
        "se": float(se),
        "p_value": float(p),
        "OR": float(or_),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "family": family,
        "model": model,
    }


def fit_formula(
    df: pd.DataFrame,
    formula: str,
    family: str = "linear",
) -> dict:
    """Fit a regression using a statsmodels formula string.

    Useful for complex models (e.g. interactions, splines, C() factors).
    """
    if family == "logistic":
        model = smf.logit(formula, data=df).fit(disp=0)
    elif family == "linear":
        model = smf.ols(formula, data=df).fit()
    else:
        raise ValueError("family must be 'linear' or 'logistic'")

    return {
        "family": family,
        "n": int(model.nobs),
        "params": model.params,
        "pvalues": model.pvalues,
        "rsquared": getattr(model, "rsquared", np.nan),
        "prsquared": getattr(model, "prsquared", np.nan),
        "model": model,
    }


def stratified_association(
    df: pd.DataFrame,
    outcome: str,
    snp_col: str,
    strata_col: str,
    covariates: list[str] | None = None,
    scale_covariates: list[str] | None = None,
    family: str = "auto",
) -> pd.DataFrame:
    """Run single-SNP association within each stratum (e.g. sex, age group).

    Returns
    -------
    pd.DataFrame
        One row per stratum with estimate, SE, p, n.
    """
    results = []
    for stratum, sub in df.groupby(strata_col):
        try:
            res = fit_snp_association(
                sub, outcome, snp_col, covariates, scale_covariates, family
            )
            res["stratum"] = stratum
            results.append(res)
        except ValueError as e:
            results.append({
                "stratum": stratum,
                "n": len(sub),
                "error": str(e),
            })

    return pd.DataFrame(results)


def interaction_test(
    df: pd.DataFrame,
    outcome: str,
    snp_col: str,
    interaction_col: str,
    covariates: list[str] | None = None,
    scale_covariates: list[str] | None = None,
    family: str = "auto",
) -> dict:
    """Test SNP × interaction_col interaction using statsmodels formula."""
    covs = covariates or []
    base_terms = [snp_col, interaction_col, f"{snp_col}:{(interaction_col)}"] + covs
    data = df[[outcome] + base_terms].copy()
    data = data.dropna()

    if scale_covariates:
        for c in scale_covariates:
            if c in data.columns:
                data[c] = standardize(data[c])

    formula_rhs = " + ".join(base_terms)
    formula = f"{outcome} ~ {formula_rhs}"
    return fit_formula(data, formula, family)


def conditional_analysis(
    df: pd.DataFrame,
    outcome: str,
    primary_snp: str,
    conditional_snp: str,
    covariates: list[str] | None = None,
    scale_covariates: list[str] | None = None,
    family: str = "auto",
) -> pd.DataFrame:
    """Fit primary SNP association adjusting for a second SNP (conditional analysis).

    Returns effects for both SNPs in a single model.
    """
    data = _prepare_data(
        df, outcome, primary_snp,
        covariates=[conditional_snp] + (covariates or []) if covariates else [conditional_snp],
        scale_covariates=scale_covariates,
    )

    X_cols = [primary_snp, conditional_snp] + (covariates or [])
    X = data[X_cols].copy()
    X = add_constant(X, has_constant="add")

    y = data[outcome]
    is_binary = bool(y.nunique() == 2 and sorted(y.unique()) == [0, 1])
    if family == "auto":
        family = "logistic" if is_binary else "linear"

    if family == "logistic":
        model = sm.Logit(y, X).fit(disp=0)
    else:
        model = sm.OLS(y, X).fit()

    res = []
    for snp in [primary_snp, conditional_snp]:
        beta = model.params[snp]
        se = model.bse[snp]
        p = model.pvalues[snp]
        if family == "logistic":
            ci = model.conf_int(alpha=0.05).loc[snp]
            or_ = np.exp(beta)
            ci_l = np.exp(ci[0])
            ci_u = np.exp(ci[1])
        else:
            or_ = np.nan
            ci_l, ci_u = format_ci(beta, se)
        res.append({
            "snp": snp,
            "role": "primary" if snp == primary_snp else "conditional",
            "beta": float(beta),
            "se": float(se),
            "p_value": float(p),
            "OR": float(or_),
            "ci_lower": float(ci_l),
            "ci_upper": float(ci_u),
            "n": int(len(data)),
            "family": family,
        })

    return pd.DataFrame(res)
