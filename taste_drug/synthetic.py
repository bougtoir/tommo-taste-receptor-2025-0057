"""Synthetic data generators for unit tests and offline development.

All data produced by this module are explicitly simulated and are NOT derived
from the dbTMM or any real cohort. They are intended only to exercise the
analysis functions in an environment without access to protected data.
"""

from __future__ import annotations

import pandas as pd
import numpy as np


def _rng(seed: int | None = None) -> np.random.Generator:
    return np.random.default_rng(seed)


def prescription_records(
    n_patients: int = 100,
    atc_codes: list[str] = ("C10AA01", "C09CA01"),
    end_date: str = "2020-12-31",
    max_purchases: int = 12,
    pills_per_package: int = 100,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate a synthetic longitudinal prescription purchase data frame."""
    rng = _rng(seed)
    end = pd.to_datetime(end_date)
    rows = []
    for pid in range(1, n_patients + 1):
        atc = rng.choice(atc_codes)
        n_purch = rng.integers(2, max_purchases + 1)
        start = end - pd.Timedelta(days=rng.integers(365, 730))
        dates = sorted(rng.choice(pd.date_range(start, end, freq="D"), size=n_purch, replace=False))
        for i, d in enumerate(dates):
            n_pkg = int(rng.integers(1, 4))
            if i == n_purch - 1:
                # last purchase often has unknown next interval
                n_pkg = int(rng.integers(1, 3))
            rows.append({
                "patient_id": f"P{pid:04d}",
                "event_date": d,
                "atc_code": atc,
                "n_packages": n_pkg,
                "pills_per_package": pills_per_package,
                "daily_dose": 1.0,
            })
    return pd.DataFrame(rows)


def switching_records(
    n_patients: int = 500,
    atc_a: str = "N05CF01",
    atc_b: str = "N05CF02",
    switch_prob: float = 0.3,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate synthetic zopiclone/zolpidem-style switch records."""
    rng = _rng(seed)
    rows = []
    for pid in range(1, n_patients + 1):
        n_presc = rng.integers(3, 10)
        start = pd.Timestamp("2010-01-01")
        switcher = rng.random() < switch_prob
        dates = pd.date_range(start, periods=n_presc, freq="ME")[:n_presc]
        first_atc = atc_a
        if switcher:
            switch_point = rng.integers(2, max(3, n_presc))
            atcs = [atc_a] * switch_point + [atc_b] * (n_presc - switch_point)
        else:
            atcs = [first_atc] * n_presc
            # occasional inconsistent try of atc_b
            if rng.random() < 0.1:
                pos = rng.integers(1, n_presc)
                atcs[pos] = atc_b
        for d, a in zip(dates, atcs):
            rows.append({
                "patient_id": f"P{pid:04d}",
                "event_date": d,
                "atc_code": a,
            })
    return pd.DataFrame(rows)


def survey_records(
    n_patients: int = 200,
    atc_prefixes: list[str] = ("C10A", "C09C"),
    seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic two-wave survey medication records."""
    rng = _rng(seed)
    baseline_rows = []
    followup_rows = []
    for pid in range(1, n_patients + 1):
        n_drugs = rng.integers(1, 4)
        for _ in range(n_drugs):
            atc = rng.choice(atc_prefixes) + f"{rng.integers(1, 9):02d}"
            drug = f"Drug_{atc}"
            dose = float(rng.choice([2.5, 5.0, 10.0]))
            freq = float(rng.choice([1, 2, 3]))
            baseline_rows.append({
                "patient_id": f"P{pid:04d}",
                "drug_name": drug,
                "atc_code": atc,
                "dose_per_use": dose,
                "frequency": freq,
                "duration": 365,
            })

        # follow-up: some stop, some start, some switch/dose change
        for drug_info in baseline_rows[-n_drugs:]:
            dice = rng.random()
            if dice < 0.2:
                continue  # stopped
            new_drug = drug_info.copy()
            if dice < 0.3:
                new_drug["atc_code"] = rng.choice(atc_prefixes) + f"{rng.integers(1, 9):02d}"
                new_drug["drug_name"] = f"Drug_{new_drug['atc_code']}"
            elif dice < 0.5:
                new_drug["dose_per_use"] = float(rng.choice([2.5, 5.0, 10.0]))
            followup_rows.append(new_drug)

    return pd.DataFrame(baseline_rows), pd.DataFrame(followup_rows)


def genotype_table(
    n_patients: int = 200,
    snps: list[str] = ("rs6488335", "rs2599404"),
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate synthetic additive genotype dosages (0/1/2)."""
    rng = _rng(seed)
    rows = []
    for pid in range(1, n_patients + 1):
        row = {"patient_id": f"P{pid:04d}"}
        for s in snps:
            maf = float(rng.uniform(0.1, 0.45))
            row[s] = int(rng.binomial(2, maf))
        rows.append(row)
    return pd.DataFrame(rows)


def covariates(
    n_patients: int = 200,
    with_pcs: bool = True,
    n_pcs: int = 10,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate synthetic covariates: age, sex, PCs."""
    rng = _rng(seed)
    rows = []
    for pid in range(1, n_patients + 1):
        row = {
            "patient_id": f"P{pid:04d}",
            "age": float(rng.normal(55, 10)),
            "sex": int(rng.choice([0, 1])),
        }
        if with_pcs:
            for i in range(1, n_pcs + 1):
                row[f"PC{i}"] = float(rng.normal(0, 1))
        rows.append(row)
    return pd.DataFrame(rows)


def full_synthetic_dataset(
    n_patients: int = 200,
    phenotype: str = "switch",
    seed: int | None = 42,
) -> pd.DataFrame:
    """Return a single merged synthetic data frame for a chosen phenotype.

    phenotype choices: "mpr", "persistence", "switch", "survey_change".
    """
    rng = _rng(seed)
    if phenotype in ("mpr", "persistence"):
        purch = prescription_records(n_patients=n_patients, seed=seed)
        from .phenotypes import compute_mpr, compute_persistence
        pheno = compute_mpr(purch) if phenotype == "mpr" else compute_persistence(purch)
    elif phenotype == "switch":
        purch = switching_records(n_patients=n_patients, seed=seed)
        from .phenotypes import classify_switch
        pheno = classify_switch(purch)
    else:
        b, f = survey_records(n_patients=n_patients, seed=seed)
        from .surveys import classify_survey_change, build_outcome_table
        merged = classify_survey_change(b, f)
        pheno = build_outcome_table(merged, collapse=False)
        pheno = pheno.rename(columns={"outcome_change": "phenotype"})

    geno = genotype_table(n_patients=n_patients, seed=seed)
    cov = covariates(n_patients=n_patients, seed=seed)

    merged = pheno.merge(geno, on="patient_id").merge(cov, on="patient_id")
    return merged
