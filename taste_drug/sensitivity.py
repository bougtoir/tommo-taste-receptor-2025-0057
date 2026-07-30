"""Sensitivity and robustness analysis wrappers.

These helpers systematically vary phenotype definitions, covariate sets, and
stratification choices so that robustness of association findings can be reported.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Callable, Any

from .phenotypes import compute_mpr, compute_persistence, classify_switch
from .associations import fit_snp_association, fit_formula
from .utils import validate_columns


def grid_phenotype_thresholds(
    df: pd.DataFrame,
    phenotype_func: Callable[..., pd.DataFrame],
    param_grid: dict[str, list[Any]],
    id_col: str = "patient_id",
) -> pd.DataFrame:
    """Run a phenotype function across a grid of parameter values.

    Parameters
    ----------
    df : pd.DataFrame
        Prescription records.
    phenotype_func : Callable
        Function returning a DataFrame (e.g. ``compute_mpr`` or ``classify_switch``).
    param_grid : dict[str, list]
        Parameter names and lists of values.
    id_col : str
        Column used to count number of included participants.

    Returns
    -------
    pd.DataFrame
        One row per parameter combination with n and key phenotype statistics.
    """
    from itertools import product

    keys = list(param_grid.keys())
    values = [param_grid[k] for k in keys]
    results = []

    for combo in product(*values):
        kwargs = dict(zip(keys, combo))
        try:
            pheno = phenotype_func(df, **kwargs)
            if pheno.empty:
                results.append({**kwargs, "n": 0, "status": "empty"})
                continue
            stats = {"n": pheno[id_col].nunique()}
            if "mpr" in pheno.columns:
                stats["mean_mpr"] = float(pheno["mpr"].mean())
                stats["std_mpr"] = float(pheno["mpr"].std())
            if "persistent" in pheno.columns:
                stats["persistent_rate"] = float(pheno["persistent"].mean())
            if "switch_to_b" in pheno.columns:
                stats["switch_rate"] = float(pheno["switch_to_b"].mean())
            results.append({**kwargs, **stats, "status": "ok"})
        except Exception as e:
            results.append({**kwargs, "n": 0, "status": f"error: {e}"})

    return pd.DataFrame(results)


def covariate_sensitivity(
    df: pd.DataFrame,
    outcome: str,
    snp_col: str,
    covariate_sets: dict[str, list[str] | str],
    scale_covariates: list[str] | None = None,
    family: str = "auto",
) -> pd.DataFrame:
    """Run a SNP association with different covariate models.

    covariate_sets values can be a list of column names or a formula RHS string.
    """
    rows = []
    for name, covs in covariate_sets.items():
        if isinstance(covs, str):
            formula = f"{outcome} ~ {snp_col} + {covs}"
            try:
                res = fit_formula(df, formula, family=family)
                p = float(res["pvalues"][snp_col])
                beta = float(res["params"][snp_col])
            except Exception as e:
                rows.append({"model": name, "error": str(e)})
                continue
            rows.append({
                "model": name,
                "n": res["n"],
                "beta": beta,
                "p_value": p,
                "family": res["family"],
            })
        else:
            try:
                res = fit_snp_association(
                    df, outcome, snp_col,
                    covariates=covs,
                    scale_covariates=scale_covariates,
                    family=family,
                )
                rows.append({
                    "model": name,
                    "n": res["n"],
                    "beta": res["beta"],
                    "se": res["se"],
                    "p_value": res["p_value"],
                    "OR": res["OR"],
                    "ci_lower": res["ci_lower"],
                    "ci_upper": res["ci_upper"],
                    "family": res["family"],
                })
            except Exception as e:
                rows.append({"model": name, "error": str(e)})

    return pd.DataFrame(rows)


def active_comparator_sensitivity(
    cases: pd.DataFrame,
    controls: pd.DataFrame,
    genotype_df: pd.DataFrame,
    outcome: str,
    snp_col: str,
    covariates: list[str] | None = None,
    scale_covariates: list[str] | None = None,
    family: str = "logistic",
) -> dict:
    """Fit an active-comparator design model by stacking cases and matched controls.

    Useful when comparing two medications within the same class (e.g. zopiclone
    vs zolpidem). The genotype and covariate data frames are expected to be
    pre-merged onto the case/control data frame.
    """
    combined = pd.concat([cases, controls], ignore_index=True)
    combined = combined.dropna(subset=[outcome, snp_col])
    return fit_snp_association(
        combined, outcome, snp_col,
        covariates=covariates,
        scale_covariates=scale_covariates,
        family=family,
    )


def negative_control_sensitivity(
    df: pd.DataFrame,
    outcome: str,
    snp_col: str,
    negative_drugs: list[str],
    covariates: list[str] | None = None,
    scale_covariates: list[str] | None = None,
    family: str = "auto",
) -> pd.DataFrame:
    """Run the same association model on negative-control drug classes.

    If the SNP is strongly associated with negative-control outcomes, the
    phenotype may be capturing health-care access rather than taste-mediated
    drug behaviour.
    """
    validate_columns(df, [outcome, snp_col], context="negative_control_sensitivity")
    rows = []
    for drug in negative_drugs:
        sub = df[df.get("drug_class", drug) == drug]
        try:
            res = fit_snp_association(
                sub, outcome, snp_col,
                covariates=covariates,
                scale_covariates=scale_covariates,
                family=family,
            )
            rows.append({
                "drug_class": drug,
                "n": res["n"],
                "beta": res["beta"],
                "p_value": res["p_value"],
                "OR": res["OR"],
            })
        except Exception as e:
            rows.append({"drug_class": drug, "n": len(sub), "error": str(e)})
    return pd.DataFrame(rows)
