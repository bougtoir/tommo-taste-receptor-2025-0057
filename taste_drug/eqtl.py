"""eQTL annotation helpers for taste-receptor functional interpretation.

These functions read GTEx / eQTL Catalog summary statistics and prepare inputs
for colocalisation (coloc) and fine-mapping (SuSiE/FINEMAP).
"""

from __future__ import annotations

import pandas as pd
import numpy as np


def parse_gtex_eqtl(
    path: str,
    rsid_col: str = "variant_id",
    gene_col: str = "gene_id",
    pval_col: str = "pval_nominal",
    beta_col: str = "slope",
    se_col: str = "slope_se",
    maf_col: str | None = "maf",
    tissue: str | None = None,
) -> pd.DataFrame:
    """Read a GTEx v8 all-genes cis-eQTL summary-statistics file.

    Parameters
    ----------
    path : str
        Path to a GTEx eQTL file (tab-separated).
    rsid_col, gene_col, pval_col, beta_col, se_col, maf_col : str
        Column names.
    tissue : str | None
        Tissue name to attach as a column.

    Returns
    -------
    pd.DataFrame
    """
    usecols = [c for c in [rsid_col, gene_col, pval_col, beta_col, se_col, maf_col] if c]
    df = pd.read_table(path, usecols=usecols, low_memory=False)
    df = df.rename(columns={
        rsid_col: "rsid",
        gene_col: "gene_id",
        pval_col: "pvalue",
        beta_col: "beta",
        se_col: "se",
    })
    if maf_col:
        df = df.rename(columns={maf_col: "maf"})
    if tissue:
        df["tissue"] = tissue
    return df


def subset_eqtl_region(
    eqtl_df: pd.DataFrame,
    chrom: str,
    start: int,
    end: int,
    rsid_to_pos: dict[str, int] | None = None,
    pos_col: str | None = None,
) -> pd.DataFrame:
    """Subset eQTL results to a genomic region.

    Either ``pos_col`` must be present in ``eqtl_df`` or ``rsid_to_pos`` must be
    provided.
    """
    df = eqtl_df.copy()
    if pos_col and pos_col in df.columns:
        df = df[(df[pos_col] >= start) & (df[pos_col] <= end)]
    elif rsid_to_pos:
        df["__pos__"] = df["rsid"].map(rsid_to_pos)
        df = df[(df["__pos__"] >= start) & (df["__pos__"] <= end)].drop(columns="__pos__")
    else:
        raise ValueError("Either pos_col or rsid_to_pos is required")
    return df


def format_coloc_input(
    gwas_df: pd.DataFrame,
    eqtl_df: pd.DataFrame,
    rsid_col: str = "rsid",
    gwas_beta_col: str = "beta",
    gwas_se_col: str = "se",
    gwas_p_col: str = "pvalue",
    eqtl_beta_col: str = "beta",
    eqtl_se_col: str = "se",
    eqtl_p_col: str = "pvalue",
    maf_col: str = "maf",
) -> dict:
    """Format two summary-statistic tables into a coloc-style dataset dictionary.

    Parameters
    ----------
    gwas_df, eqtl_df : pd.DataFrame
        Summary statistics for the same LD-matched region.
    rsid_col : str
        Shared rsid column name.

    Returns
    -------
    dict
        ``{"D1": {...}, "D2": {...}}`` ready to pass to ``coloc.abf``.
    """
    merged = pd.merge(
        gwas_df.rename(columns={
            gwas_beta_col: "beta_gwas",
            gwas_se_col: "se_gwas",
            gwas_p_col: "p_gwas",
            maf_col: "maf_gwas",
        }),
        eqtl_df.rename(columns={
            eqtl_beta_col: "beta_eqtl",
            eqtl_se_col: "se_eqtl",
            eqtl_p_col: "p_eqtl",
            maf_col: "maf_eqtl",
        }),
        on=rsid_col,
        how="inner",
    )

    merged = merged.dropna(subset=["beta_gwas", "se_gwas", "beta_eqtl", "se_eqtl"])
    n = len(merged)
    if n == 0:
        raise ValueError("No overlapping variants between GWAS and eQTL")

    # use a single MAF column if both are present
    if "maf_gwas" in merged.columns and merged["maf_gwas"].notna().all():
        maf = merged["maf_gwas"].astype(float)
    elif "maf_eqtl" in merged.columns and merged["maf_eqtl"].notna().all():
        maf = merged["maf_eqtl"].astype(float)
    else:
        maf = np.ones(n) * np.nan

    return {
        "D1": {
            "beta": merged["beta_gwas"].astype(float).values,
            "varbeta": merged["se_gwas"].astype(float).values ** 2,
            "snp": merged[rsid_col].values,
            "position": np.arange(n),
            "type": "quant",
            "MAF": maf.values,
            "N": 1,
        },
        "D2": {
            "beta": merged["beta_eqtl"].astype(float).values,
            "varbeta": merged["se_eqtl"].astype(float).values ** 2,
            "snp": merged[rsid_col].values,
            "position": np.arange(n),
            "type": "quant",
            "MAF": maf.values,
            "N": 1,
        },
    }


def annotate_variants(
    gwas_df: pd.DataFrame,
    eqtl_df: pd.DataFrame,
    rsid_col: str = "rsid",
    gene_col: str = "gene_id",
    pval_col: str = "pvalue",
    top_n: int = 1,
    pvalue_threshold: float = 1e-5,
) -> pd.DataFrame:
    """Join GWAS summary statistics with eQTL information for lead variants.

    Returns a data frame with the top eQTL gene and p-value for each GWAS variant.
    """
    if rsid_col not in gwas_df.columns:
        raise ValueError(f"GWAS df missing {rsid_col}")

    # keep only nominally significant eQTLs
    sig_eqtl = eqtl_df[eqtl_df[pval_col] <= pvalue_threshold].copy()
    if sig_eqtl.empty:
        return gwas_df.copy()

    # pick the most significant gene per variant
    sig_eqtl = sig_eqtl.sort_values(pval_col)
    top_eqtl = sig_eqtl.groupby(rsid_col, as_index=False).first()
    top_eqtl = top_eqtl[[rsid_col, gene_col, pval_col]].rename(
        columns={gene_col: "eqtl_gene", pval_col: "eqtl_pvalue"}
    )

    return gwas_df.merge(top_eqtl, on=rsid_col, how="left")
