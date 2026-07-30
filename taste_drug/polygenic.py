"""Polygenic score (PGS) calculation and association tests.

Mirrors the PRS-CS + PLINK-score workflow described in Cordioli et al. (2024).
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from .associations import fit_snp_association
from .utils import standardize, validate_columns


def compute_pgs(
    genotype_df: pd.DataFrame,
    weights: pd.DataFrame,
    patient_col: str = "patient_id",
    snp_col: str = "rsid",
    effect_allele_col: str = "effect_allele",
    weight_col: str = "weight",
    dosage_cols: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Compute a polygenic score from per-SNP dosages and weights.

    Parameters
    ----------
    genotype_df : pd.DataFrame
        Long-format dosages or a wide matrix. If long, columns must include
        patient_col, snp_col, and a dosage column.
    weights : pd.DataFrame
        Data frame with SNP IDs, effect allele, and weights.
    patient_col, snp_col, effect_allele_col, weight_col : str
        Column names in the two data frames.
    dosage_cols : dict[str, str] | None
        If genotype_df is in long format, map ``{snp: dosage_column}``. Not used
        if genotype_df already has one column per SNP.

    Returns
    -------
    pd.DataFrame
        patient_id and pgs (raw) and pgs_std (z-scored).
    """
    validate_columns(weights, [snp_col, effect_allele_col, weight_col], context="compute_pgs weights")
    weights = weights.copy()
    weights["__abs_weight__"] = weights[weight_col].abs()

    # wide format
    if patient_col in genotype_df.columns and snp_col in genotype_df.columns:
        long = genotype_df[[patient_col, snp_col, "dosage"]]
    elif dosage_cols is not None:
        long = genotype_df[[patient_col] + list(dosage_cols.values())].melt(
            id_vars=patient_col, var_name=snp_col, value_name="dosage"
        )
    else:
        wide = genotype_df.copy()
        validate_columns(wide, [patient_col], context="compute_pgs genotype")
        long = wide.melt(id_vars=patient_col, var_name=snp_col, value_name="dosage")

    merged = long.merge(
        weights[[snp_col, weight_col]],
        on=snp_col,
        how="inner",
    )
    merged["__contrib__"] = merged["dosage"] * merged[weight_col]
    pgs = merged.groupby(patient_col, as_index=False)["__contrib__"].sum()
    pgs = pgs.rename(columns={"__contrib__": "pgs"})
    pgs["pgs_std"] = standardize(pgs["pgs"])
    return pgs


def pgs_association(
    df: pd.DataFrame,
    outcome: str,
    pgs_col: str = "pgs_std",
    covariates: list[str] | None = None,
    scale_covariates: list[str] | None = None,
    family: str = "auto",
) -> dict:
    """Associate a PGS with an outcome, adjusting for covariates."""
    return fit_snp_association(
        df, outcome, pgs_col, covariates=covariates,
        scale_covariates=scale_covariates, family=family,
    )


def nested_r2(
    df: pd.DataFrame,
    outcome: str,
    pgs_col: str = "pgs_std",
    base_covariates: list[str] | None = None,
    full_covariates: list[str] | None = None,
    family: str = "auto",
) -> dict:
    """Compare a baseline model vs a model including the PGS.

    Returns incremental R^2 (linear) or McFadden pseudo-R^2 (logistic).
    """
    import statsmodels.api as sm
    from statsmodels.tools import add_constant

    base_covs = base_covariates or []
    full_covs = (full_covariates or []) + [pgs_col]

    data = df[[outcome] + base_covs + full_covs].dropna()
    y = data[outcome]
    is_binary = bool(y.nunique() == 2 and sorted(y.unique()) == [0, 1])
    if family == "auto":
        family = "logistic" if is_binary else "linear"

    def _fit(cols):
        X = data[cols].copy()
        X = add_constant(X, has_constant="add")
        if family == "logistic":
            m = sm.Logit(y, X).fit(disp=0)
            return m, m.prsquared
        else:
            m = sm.OLS(y, X).fit()
            return m, m.rsquared

    base_model, base_r2 = _fit(base_covs)
    full_model, full_r2 = _fit(full_covs)

    return {
        "family": family,
        "n": int(len(data)),
        "base_r2": float(base_r2),
        "full_r2": float(full_r2),
        "incremental_r2": float(full_r2 - base_r2),
        "base_model": base_model,
        "full_model": full_model,
    }
