"""Two-point survey medication phenotype extraction.

The dbTMM/Tommo study uses baseline and follow-up survey medication records
rather than continuous pharmacy registers. This module derives prescription
change categories comparable to the trajectory phenotypes.
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from .utils import validate_columns


def classify_survey_change(
    baseline: pd.DataFrame,
    followup: pd.DataFrame,
    patient_col: str = "patient_id",
    drug_col: str = "drug_name",
    atc_col: str = "atc_code",
    dose_col: str = "dose_per_use",
    freq_col: str = "frequency",
    duration_col: str = "duration",
    route_col: str | None = None,
    atc_level: int = 5,
) -> pd.DataFrame:
    """Classify medication use change between two survey waves.

    Parameters
    ----------
    baseline, followup : pd.DataFrame
        Data frames with medication records at each wave.
    patient_col : str
        Participant identifier column.
    drug_col : str
        Free-text drug name (used for reporting only).
    atc_col : str
        ATC code column.
    dose_col : str
        Dose per use.
    freq_col : str
        Frequency of use (times per day / week; numeric).
    duration_col : str
        Duration of use.
    route_col : str | None
        Route of administration. If given, oral vs non-oral flags are added.
    atc_level : int
        ATC level (3, 4, or 5) used to group medications into classes.

    Returns
    -------
    pd.DataFrame
        One row per (patient, atc_prefix). Columns include drug status at each
        wave and a change category: started, stopped, continued, switched,
        dose_changed, or unchanged.
    """
    for df in [baseline, followup]:
        validate_columns(df, [patient_col, atc_col], context="classify_survey_change")

    def _atc_prefix(atc: pd.Series) -> pd.Series:
        return atc.astype(str).str[:atc_level].str.upper()

    def _standardize(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
        d = df.copy()
        d["__atc_prefix__"] = _atc_prefix(d[atc_col])
        d = d[[patient_col, "__atc_prefix__", drug_col, dose_col, freq_col, duration_col] +
              ([route_col] if route_col else [])]
        # aggregate duplicates within same (patient, prefix) wave by taking the
        # record with the highest reported frequency
        d["__freq_num__"] = pd.to_numeric(d[freq_col], errors="coerce").fillna(0)
        d = d.sort_values("__freq_num__", ascending=False)
        d = d.groupby([patient_col, "__atc_prefix__"], as_index=False).first()
        d["__wave__"] = prefix
        return d

    b = _standardize(baseline, "baseline")
    f = _standardize(followup, "followup")

    merged = pd.merge(
        b, f,
        on=[patient_col, "__atc_prefix__"],
        how="outer",
        suffixes=("_b", "_f"),
        indicator=True,
    )

    def _category(row: pd.Series) -> str:
        if row["_merge"] == "left_only":
            return "stopped"
        if row["_merge"] == "right_only":
            return "started"
        # both waves present
        dose_b = pd.to_numeric(row[f"{dose_col}_b"], errors="coerce")
        dose_f = pd.to_numeric(row[f"{dose_col}_f"], errors="coerce")
        freq_b = pd.to_numeric(row[f"{freq_col}_b"], errors="coerce")
        freq_f = pd.to_numeric(row[f"{freq_col}_f"], errors="coerce")

        if pd.notna(dose_b) and pd.notna(dose_f) and dose_b != dose_f:
            return "dose_changed"
        if pd.notna(freq_b) and pd.notna(freq_f) and freq_b != freq_f:
            return "frequency_changed"
        if row[f"{drug_col}_b"] != row[f"{drug_col}_f"]:
            return "switched"
        return "unchanged"

    merged["change_category"] = merged.apply(_category, axis=1)
    merged = merged.rename(columns={patient_col: "patient_id", "__atc_prefix__": "atc_prefix"})

    # binary indicators for analysis
    for cat in ["started", "stopped", "switched", "dose_changed", "frequency_changed", "unchanged"]:
        merged[f"is_{cat}"] = (merged["change_category"] == cat).astype(int)

    if route_col:
        merged["oral_b"] = merged[f"{route_col}_b"].astype(str).str.contains("経口|oral", case=False, na=False)
        merged["oral_f"] = merged[f"{route_col}_f"].astype(str).str.contains("経口|oral", case=False, na=False)

    return merged


def build_outcome_table(
    change_df: pd.DataFrame,
    atc_prefixes: list[str] | None = None,
    collapse: bool = True,
) -> pd.DataFrame:
    """Aggregate the per-(patient, atc_prefix) change table to one row per patient.

    Parameters
    ----------
    change_df : pd.DataFrame
        Output from ``classify_survey_change``.
    atc_prefixes : list[str] | None
        Specific ATC prefixes to summarise. If None, all observed prefixes are used.
    collapse : bool
        If True, any change (started, stopped, switched, dose_changed) in any
        of the selected classes becomes a single binary outcome.

    Returns
    -------
    pd.DataFrame
        One row per patient with binary outcome(s).
    """
    if atc_prefixes is None:
        atc_prefixes = sorted(change_df["atc_prefix"].dropna().unique().tolist())

    rows = []
    for pid, g in change_df.groupby("patient_id"):
        g = g[g["atc_prefix"].isin(atc_prefixes)]
        any_change = int((g["change_category"] != "unchanged").any())
        changed_classes = g[g["change_category"] != "unchanged"]["atc_prefix"].unique().tolist()
        row = {"patient_id": pid, "any_change": any_change,
               "n_classes": len(g["atc_prefix"].unique()),
               "changed_classes": changed_classes}
        if collapse:
            row["outcome_change"] = any_change
        else:
            for prefix in atc_prefixes:
                sub = g[g["atc_prefix"] == prefix]
                if sub.empty:
                    row[f"change_{prefix}"] = 0
                else:
                    row[f"change_{prefix}"] = int((sub["change_category"] != "unchanged").any())
        rows.append(row)

    return pd.DataFrame(rows)
