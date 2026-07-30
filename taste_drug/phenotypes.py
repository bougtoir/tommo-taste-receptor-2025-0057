"""Compute prescription-trajectory phenotypes: MPR, persistence, and switching.

This module implements the logic used by Cordioli et al. (2024) and
Einarsson et al. (2025) for deriving adherence (MPR), persistence, and
consistent within-class switching from longitudinal prescription records.
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from .utils import validate_columns


def compute_mpr(
    df: pd.DataFrame,
    patient_col: str = "patient_id",
    date_col: str = "event_date",
    atc_col: str = "atc_code",
    packages_col: str = "n_packages",
    pills_per_package_col: str = "pills_per_package",
    daily_dose_col: str | None = "daily_dose",
    gap_days: int = 150,
    max_mpr: float = 1.1,
    min_obs_days: int = 365,
    min_purchases: int = 2,
) -> pd.DataFrame:
    """Compute Medication Possession Ratio (MPR) per patient following Cordioli et al.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format purchase records. Required columns: patient_col, date_col,
        atc_col, packages_col, pills_per_package_col. If daily_dose_col is None,
        a default dose of 1 tablet/day is assumed.
    patient_col, date_col, atc_col, packages_col, pills_per_package_col : str
        Column names.
    daily_dose_col : str | None
        Column with prescribed daily dose (tablets/day). If None, dose=1.
    gap_days : int
        Purchases separated by more than ``gap_days`` beyond available supply are
        treated as treatment interruptions and excluded from MPR calculation.
    max_mpr : float
        Observations with MPR > max_mpr are excluded as stockpiling/overbuying.
    min_obs_days : int
        Minimum total observation days to be retained.
    min_purchases : int
        Minimum number of purchases required.

    Returns
    -------
    pd.DataFrame
        One row per patient with columns: patient_id, atc, first_date,
        tot_pills, tot_days, n_purchases, mpr, mpr_std.
    """
    required = [patient_col, date_col, atc_col, packages_col, pills_per_package_col]
    validate_columns(df, required, context="compute_mpr")

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    if daily_dose_col is None:
        df["__dose__"] = 1.0
        dose_col = "__dose__"
    else:
        dose_col = daily_dose_col

    df = df.sort_values([patient_col, date_col, atc_col])

    def _patient_trajectory(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()
        if len(g) < min_purchases:
            return pd.DataFrame()
        if g[pills_per_package_col].isna().any():
            return pd.DataFrame()

        # days to next purchase
        g["__days_next__"] = (g[date_col].shift(-1) - g[date_col]).dt.days

        # initial pill count per purchase
        # If packages_col == 0, impute the number of packages from the interval:
        # q = days_next // pills_per_package, n_pills = q * pills_per_package / dose
        def _calc_n_pills(row: pd.Series) -> float:
            days_next = row["__days_next__"]
            pills_per_pkg = row[pills_per_package_col]
            n_pkg = row[packages_col]
            dose = row[dose_col]
            if pd.isna(days_next):
                return np.nan
            if n_pkg == 0:
                q = int(days_next // pills_per_pkg)
                return (q * pills_per_pkg) / dose
            return (n_pkg * pills_per_pkg) / dose

        g["__n_pills__"] = g.apply(_calc_n_pills, axis=1)

        # change_type for a row is True when current ATC differs from previous row.
        # The next row's change_type indicates whether the next purchase is a
        # different formulation than the current one.
        g["__change_type__"] = g[atc_col] != g[atc_col].shift(1)
        g["__lead_change_type__"] = g["__change_type__"].shift(-1)

        # If the next purchase is a different formulation and the interval is shorter
        # than the available pills, only count the interval as used pills.
        g["__n_pills__"] = np.where(
            (g["__lead_change_type__"] == True) & (g["__days_next__"] <= g["__n_pills__"]),
            g["__days_next__"],
            g["__n_pills__"],
        )

        # detect gaps where days without pills exceed gap_days
        g["__gap__"] = g["__days_next__"] > (g["__n_pills__"] + gap_days)
        g.loc[g["__gap__"], "__days_next__"] = np.nan
        g.loc[g["__gap__"], "__n_pills__"] = np.nan

        tot_pills = g["__n_pills__"].sum(skipna=True)
        tot_days = g["__days_next__"].sum(skipna=True)

        if pd.isna(tot_days) or tot_days < min_obs_days or tot_pills <= 0:
            return pd.DataFrame()

        mpr = tot_pills / tot_days
        result = pd.DataFrame({
            patient_col: [g[patient_col].iloc[0]],
            atc_col: [g[atc_col].iloc[0]],
            f"first_{date_col}": [g[date_col].iloc[0]],
            "n_purchases": [int((~g["__n_pills__"].isna()).sum())],
            "tot_pills": [tot_pills],
            "tot_days": [tot_days],
            "mpr": [mpr],
        })
        return result

    results = []
    for _, g in df.groupby(patient_col, group_keys=False):
        traj = _patient_trajectory(g)
        if not traj.empty:
            results.append(traj)

    if not results:
        return pd.DataFrame()
    out = pd.concat(results, ignore_index=True)
    out = out[out["mpr"] <= max_mpr]
    if out.empty:
        return out
    out["mpr_std"] = (out["mpr"] - out["mpr"].mean()) / out["mpr"].std(ddof=0)
    out = out.rename(columns={atc_col: "atc"})
    return out


def compute_persistence(
    df: pd.DataFrame,
    patient_col: str = "patient_id",
    date_col: str = "event_date",
    min_persistence_days: int = 365,
    observation_end: pd.Timestamp | str | None = None,
    min_buffer_days: int = 730,
) -> pd.DataFrame:
    """Define persistence as >= min_persistence_days vs single-purchase early discontinuation.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format purchase records.
    observation_end : pd.Timestamp | str | None
        End of follow-up for each patient. If None, the last event in the data is used
        for each patient (simplification).
    min_buffer_days : int
        For single-purchase early discontinuation, require that the purchase is at least
        ``min_buffer_days`` before the end of follow-up to avoid right-censoring.

    Returns
    -------
    pd.DataFrame
        Columns: patient_id, persistent (0/1), first_date, last_date, n_purchases,
        persistent_days.
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([patient_col, date_col])

    if observation_end is None:
        global_end = df[date_col].max()
    else:
        global_end = pd.to_datetime(observation_end)

    summary = []
    for pid, g in df.groupby(patient_col, sort=False):
        n = len(g)
        first = g[date_col].iloc[0]
        last = g[date_col].iloc[-1]
        span = (last - first).days
        if n == 1:
            days_to_end = (global_end - first).days
            if days_to_end > min_buffer_days:
                summary.append({patient_col: pid, "persistent": 0,
                                "first_date": first, "last_date": last,
                                "n_purchases": n, "persistent_days": span})
        else:
            persistent = 1 if span >= min_persistence_days else 0
            summary.append({patient_col: pid, "persistent": persistent,
                            "first_date": first, "last_date": last,
                            "n_purchases": n, "persistent_days": span})

    return pd.DataFrame(summary)


def classify_switch(
    df: pd.DataFrame,
    patient_col: str = "patient_id",
    date_col: str = "event_date",
    atc_col: str = "atc_code",
    atc_a: str = "N05CF01",
    atc_b: str = "N05CF02",
    min_prescriptions: int = 3,
    switch_threshold: float = 0.5,
) -> pd.DataFrame:
    """Classify patients as switchers from atc_a to atc_b (Einarsson et al. 2025).

    Parameters
    ----------
    df : pd.DataFrame
        Long-format prescription records.
    atc_a, atc_b : str
        ATC codes for the two medications. ``atc_a`` is the initial medication.
    min_prescriptions : int
        Minimum number of prescriptions required (Einarsson used 3).
    switch_threshold : float
        Proportion of post-first-try prescriptions that must be atc_b to call a switch.

    Returns
    -------
    pd.DataFrame
        Columns: patient_id, initial_atc, n_presc, n_a, n_b, switch_to_b (0/1),
        prop_b_after_first_b, result.
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df[df[atc_col].isin([atc_a, atc_b])]
    df = df.sort_values([patient_col, date_col])

    rows = []
    for pid, g in df.groupby(patient_col, sort=False):
        if len(g) < min_prescriptions:
            continue
        first_atc = g[atc_col].iloc[0]
        n_a = int((g[atc_col] == atc_a).sum())
        n_b = int((g[atc_col] == atc_b).sum())

        result = "other"
        switch = 0
        prop_b_after = np.nan

        if first_atc == atc_a:
            first_b_mask = g[atc_col] == atc_b
            if not first_b_mask.any():
                result = "control_no_switch"
            else:
                first_b_pos = first_b_mask.values.argmax()
                after = g.iloc[first_b_pos:]
                prop_b_after = (after[atc_col] == atc_b).mean()
                if prop_b_after >= switch_threshold:
                    result = f"switch_to_{atc_b}"
                    switch = 1
                else:
                    result = "control_inconsistent"
        elif first_atc == atc_b:
            first_a_mask = g[atc_col] == atc_a
            if not first_a_mask.any():
                result = "control_no_switch_reverse"
            else:
                first_a_pos = first_a_mask.values.argmax()
                after = g.iloc[first_a_pos:]
                prop_a_after = (after[atc_col] == atc_a).mean()
                if prop_a_after >= switch_threshold:
                    result = f"switch_to_{atc_a}"
                else:
                    result = "control_inconsistent_reverse"

        rows.append({
            patient_col: pid,
            "initial_atc": first_atc,
            "n_presc": len(g),
            "n_a": n_a,
            "n_b": n_b,
            "switch_to_b": switch,
            "prop_b_after_first_b": prop_b_after,
            "result": result,
        })

    return pd.DataFrame(rows)
