"""Causal inference helpers: propensity score matching/weighting and instrumental variables.

These methods are not yet standard in candidate-gene pharmacoepidemiology, but they
are useful for (a) adjusting observed confounding in treatment-switching comparisons
and (b) using genotype as an instrument for taste-mediated exposure.

All functions are intentionally simple and use only pandas/numpy/statsmodels/scikit-learn.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import distance
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
import statsmodels.api as sm
from statsmodels.tools import add_constant

from .utils import validate_columns


def propensity_score(
    df: pd.DataFrame,
    treatment_col: str,
    covariates: list[str],
    model_type: str = "logistic",
    C: float = 1e9,
) -> tuple[pd.Series, Any]:
    """Estimate propensity scores for a binary treatment.

    Parameters
    ----------
    df : pd.DataFrame
    treatment_col : str
        Binary treatment indicator (0/1).
    covariates : list[str]
        Variables used to predict treatment.
    model_type : str
        "logistic" or "probit". Probit is fitted via Statsmodels.
    C : float
        Inverse regularization strength for sklearn LogisticRegression
        (smaller = stronger regularization; 1e9 ≈ no regularization).

    Returns
    -------
    (pd.Series of propensity scores, fitted model object)
    """
    validate_columns(df, [treatment_col] + covariates, context="propensity_score")
    data = df[[treatment_col] + covariates].dropna()
    X = data[covariates]
    y = data[treatment_col]

    if model_type == "logistic":
        m = LogisticRegression(
            penalty=None,
            solver="lbfgs",
            max_iter=1000,
        )
        m.fit(X, y)
        score = m.predict_proba(X)[:, 1]
    elif model_type == "probit":
        Xc = add_constant(X, has_constant="add")
        m = sm.Probit(y, Xc).fit(disp=0)
        score = m.predict(Xc)
    else:
        raise ValueError("model_type must be 'logistic' or 'probit'")

    return pd.Series(score, index=data.index, name="propensity_score"), m


def match_pairs(
    df: pd.DataFrame,
    treatment_col: str,
    score_col: str | None = "propensity_score",
    caliper: float | None = 0.2,
    ratio: int = 1,
    replace: bool = False,
    method: str = "nearest",
) -> pd.DataFrame:
    """1:k nearest-neighbour propensity-score matching with optional caliper.

    Parameters
    ----------
    df : pd.DataFrame
    treatment_col : str
        Binary treatment (1 = treated).
    score_col : str | None
        Column with propensity scores. If None, must estimate separately.
    caliper : float | None
        Maximum absolute difference in *logit* propensity score to allow a match.
        If None, no caliper is applied.
    ratio : int
        Number of controls to match to each treated (1 = pair matching).
    replace : bool
        Whether controls can be matched to multiple treated units.
    method : str
        "nearest" (greedy) or "optimal" (linear sum assignment for 1:1 only).

    Returns
    -------
    pd.DataFrame
        Matched subset with a ``matched_id`` column.
    """
    validate_columns(df, [treatment_col], context="match_pairs")
    if score_col is None or score_col not in df.columns:
        raise ValueError("score_col must be provided and present in df")

    df = df.copy()
    # use logit(PS) for distance to avoid boundary effects
    eps = 1e-6
    ps = df[score_col].clip(eps, 1 - eps)
    df["__logit_ps__"] = np.log(ps / (1 - ps))

    treated = df[df[treatment_col] == 1].copy()
    control = df[df[treatment_col] == 0].copy()

    if treated.empty or control.empty:
        raise ValueError("Both treated and control groups must be non-empty")

    if method == "optimal" and ratio != 1:
        raise ValueError("optimal matching is only implemented for 1:1 ratio")

    treated_idx = treated.index.to_numpy()
    control_idx = control.index.to_numpy()
    treated_scores = treated["__logit_ps__"].to_numpy().reshape(-1, 1)
    control_scores = control["__logit_ps__"].to_numpy().reshape(-1, 1)

    matches = {tid: [] for tid in treated_idx}

    if method == "optimal":
        D = distance.cdist(treated_scores, control_scores, metric="euclidean")
        if caliper is not None:
            D[D > caliper] = 1e9
        t_ind, c_ind = linear_sum_assignment(D)
        for ti, ci in zip(t_ind, c_ind):
            if caliper is None or D[ti, ci] <= caliper:
                matches[treated_idx[ti]].append(control_idx[ci])
    else:
        used = set()
        # Fit nearest-neighbors on controls
        nbrs = NearestNeighbors(n_neighbors=min(ratio, len(control_scores)), metric="euclidean")
        nbrs.fit(control_scores)
        for tid, tscore in zip(treated_idx, treated_scores):
            distances, indices = nbrs.kneighbors(tscore.reshape(1, -1))
            matched = []
            for dist, idx in zip(distances[0], indices[0]):
                if caliper is not None and dist > caliper:
                    continue
                cid = control_idx[idx]
                if not replace and cid in used:
                    continue
                matched.append(cid)
                if not replace:
                    used.add(cid)
                if len(matched) == ratio:
                    break
            matches[tid] = matched

    rows = []
    matched_ids = []
    for tid, cids in matches.items():
        if not cids:
            continue
        matched_ids.append(tid)
        rows.append(df.loc[[tid]])
        for cid in cids:
            matched_ids.append(cid)
            rows.append(df.loc[[cid]])

    if not rows:
        return pd.DataFrame(columns=df.columns)

    group_sizes = [len(cids) + 1 for cids in matches.values() if cids]
    out = pd.concat(rows).drop_duplicates()
    out["matched_id"] = np.repeat(np.arange(len(group_sizes)), group_sizes)
    out = out.drop(columns="__logit_ps__", errors="ignore")
    return out


def estimate_treatment_effect(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    covariates: list[str] | None = None,
    weight_col: str | None = None,
    family: str = "linear",
    cluster_col: str | None = None,
) -> dict:
    """Estimate average treatment effect on matched or IPTW-weighted data.

    If ``weight_col`` is provided, a weighted regression is used. Otherwise
    an unweighted OLS/Logit with covariates is fitted.
    """
    cols = [treatment_col, outcome_col]
    if covariates:
        cols += covariates
    if weight_col and weight_col not in df.columns:
        raise ValueError(f"weight_col '{weight_col}' not in df")
    validate_columns(df, cols, context="estimate_treatment_effect")

    data = df[cols + ([weight_col] if weight_col else [])].dropna()
    y = data[outcome_col]
    X = data[[treatment_col] + (covariates or [])].copy()
    X = add_constant(X, has_constant="add")

    if weight_col:
        w = data[weight_col]
    else:
        w = np.ones(len(data))

    is_binary = bool(y.nunique() == 2 and sorted(y.unique()) == [0, 1])
    if family == "auto":
        family = "logistic" if is_binary else "linear"

    if family == "logistic":
        model = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=w).fit()
    else:
        model = sm.WLS(y, X, weights=w).fit()

    return {
        "family": family,
        "n": int(model.nobs),
        "treatment_effect": float(model.params[treatment_col]),
        "se": float(model.bse[treatment_col]),
        "p_value": float(model.pvalues[treatment_col]),
        "ci_lower": float(model.conf_int().loc[treatment_col, 0]),
        "ci_upper": float(model.conf_int().loc[treatment_col, 1]),
        "model": model,
    }


def iptw_weights(
    df: pd.DataFrame,
    treatment_col: str,
    score_col: str = "propensity_score",
    stabilize: bool = True,
    trim: float | None = None,
) -> pd.Series:
    """Compute inverse probability of treatment weights.

    Parameters
    ----------
    stabilize : bool
        If True, multiply by marginal treatment probability.
    trim : float | None
        Trim propensity scores below ``trim`` and above ``1 - trim`` before
        computing weights.
    """
    ps = df[score_col].copy()
    if trim is not None:
        ps = ps.clip(trim, 1 - trim)
    treated = df[treatment_col]
    if stabilize:
        p_t = treated.mean()
        w = treated * p_t / ps + (1 - treated) * (1 - p_t) / (1 - ps)
    else:
        w = treated / ps + (1 - treated) / (1 - ps)
    return w


def iv_2sls(
    df: pd.DataFrame,
    outcome_col: str,
    endog_col: str,
    instrument_col: str,
    covariates: list[str] | None = None,
    robust: bool = True,
) -> dict:
    """Two-stage least squares with a single or multiple instruments.

    Parameters
    ----------
    outcome_col : str
        Outcome variable.
    endog_col : str
        Endogenous explanatory variable (e.g. taste PGS or reported bitterness).
    instrument_col : str
        Instrument (e.g. a TAS2R lead SNP). Can be a list of column names for
        multiple instruments.
    covariates : list[str] | None
        Exogenous controls included in both stages.
    robust : bool
        Compute Huber-White robust standard errors.

    Returns
    -------
    dict with second-stage coefficient on endog_col, SE, p-value, F-stat of
    first-stage, and the fitted second-stage model.
    """
    if isinstance(instrument_col, str):
        instruments = [instrument_col]
    else:
        instruments = list(instrument_col)

    cols = [outcome_col, endog_col] + instruments + (covariates or [])
    validate_columns(df, cols, context="iv_2sls")

    data = df[cols].dropna()
    n = len(data)
    y = data[outcome_col].to_numpy()
    x = data[endog_col].to_numpy()  # single endogenous variable
    covs = data[covariates].to_numpy() if covariates else None
    Z = data[instruments + (covariates or [])].to_numpy()

    # first stage: x ~ Z
    Zc = add_constant(Z, has_constant="add")
    first = sm.OLS(x, Zc).fit()
    x_hat = np.asarray(first.fittedvalues).ravel()

    # second stage design matrix: [const, x_hat, covariates]
    if covs is not None:
        X2 = np.column_stack([np.ones(n), x_hat, covs])
    else:
        X2 = np.column_stack([np.ones(n), x_hat])

    second = sm.OLS(y, X2).fit()
    beta = second.params[1]

    # robust sandwich SE for 2SLS
    e = y - (X2 @ second.params)
    bread = np.linalg.inv(X2.T @ X2)
    if robust:
        meat = X2.T @ np.diag(e ** 2) @ X2
        cov = bread @ meat @ bread
    else:
        sigma2 = (e @ e) / (n - X2.shape[1])
        cov = sigma2 * bread

    se = np.sqrt(np.diag(cov))
    z = beta / se[1]
    p = 2 * (1 - norm.cdf(abs(z)))

    # first-stage F-stat: test all instruments (drop covariates from first stage)
    first_f = np.nan
    first_f_pvalue = np.nan
    if len(instruments) > 0:
        Z_inst = data[instruments].to_numpy()
        Z_inst_c = add_constant(Z_inst, has_constant="add")
        first_inst = sm.OLS(x, Z_inst_c).fit()
        first_f = float(first_inst.fvalue) if first_inst.fvalue is not None else np.nan
        first_f_pvalue = float(first_inst.f_pvalue) if first_inst.f_pvalue is not None else np.nan

    return {
        "endog": endog_col,
        "instrument": instruments,
        "n": n,
        "beta_iv": float(beta),
        "se": float(se[1]),
        "p_value": float(p),
        "first_stage_f": first_f,
        "first_stage_f_pvalue": first_f_pvalue,
        "model": second,
    }


def wald_ratio(
    beta_yz: float,
    se_yz: float,
    beta_xz: float,
    se_xz: float,
) -> dict:
    """Single-SNP Wald ratio for Mendelian randomization.

    Returns IV estimate beta_yx = beta_yz / beta_xz and delta-method SE.
    """
    beta = beta_yz / beta_xz
    se = np.sqrt((se_yz / beta_xz) ** 2 + (beta_yz * se_xz / beta_xz ** 2) ** 2)
    return {
        "beta_iv": float(beta),
        "se": float(se),
        "p_value": float(2 * (1 - norm.cdf(abs(beta / se)))) if se > 0 else np.nan,
    }


def ivw_meta(
    beta_yz: np.ndarray,
    se_yz: np.ndarray,
    beta_xz: np.ndarray,
    se_xz: np.ndarray,
) -> dict:
    """Inverse-variance weighted Mendelian randomization for multiple SNPs.

    Uses summary-level GWAS/eQTL statistics.
    """
    beta_iv = beta_yz / beta_xz
    se_iv = np.sqrt((se_yz / beta_xz) ** 2 + (beta_yz * se_xz / beta_xz ** 2) ** 2)
    weights = 1.0 / se_iv ** 2
    pooled = np.sum(beta_iv * weights) / np.sum(weights)
    se_pooled = 1.0 / np.sqrt(np.sum(weights))

    from scipy.stats import norm
    p = 2 * (1 - norm.cdf(abs(pooled / se_pooled)))
    return {
        "n_snps": len(beta_iv),
        "beta_ivw": float(pooled),
        "se": float(se_pooled),
        "p_value": float(p),
    }
