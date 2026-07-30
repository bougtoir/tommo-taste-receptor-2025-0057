"""Example end-to-end workflow using synthetic data.

This script demonstrates:
1. prescription trajectory phenotyping (MPR, persistence, switching)
2. two-point survey change classification
3. candidate SNP association and sensitivity analyses

All input data are synthetic; replace with the real dbTMM extracts when running
in the offline secure environment.
"""

from __future__ import annotations

import pandas as pd
from taste_drug import phenotypes, surveys, associations, sensitivity, polygenic, synthetic


def main():
    print("=== 1. Prescription trajectory phenotypes (MPR / persistence) ===")
    purch = synthetic.prescription_records(n_patients=200, seed=1)
    mpr = phenotypes.compute_mpr(purch)
    print(mpr.head())
    print(f"MPR n={len(mpr)}, mean={mpr['mpr'].mean():.3f}\n")

    persist = phenotypes.compute_persistence(purch, observation_end="2021-01-01")
    print(persist.head())
    print(f"Persistence rate={persist['persistent'].mean():.3f}\n")

    print("=== 2. Switching phenotype (zopiclone -> zolpidem style) ===")
    switch_purch = synthetic.switching_records(n_patients=300, switch_prob=0.3, seed=2)
    switch = phenotypes.classify_switch(switch_purch)
    print(switch["result"].value_counts())
    print(f"Switch rate={switch['switch_to_b'].mean():.3f}\n")

    print("=== 3. Two-point survey change classification ===")
    baseline, followup = synthetic.survey_records(n_patients=200, seed=3)
    changes = surveys.classify_survey_change(baseline, followup)
    print(changes["change_category"].value_counts())
    outcomes = surveys.build_outcome_table(changes, collapse=True)
    print(outcomes.head())
    print(f"Any change rate={outcomes['any_change'].mean():.3f}\n")

    print("=== 4. SNP association on switch phenotype ===")
    df = synthetic.full_synthetic_dataset(n_patients=300, phenotype="switch", seed=4)
    snps = [c for c in df.columns if c.startswith("rs")]
    results = []
    for snp in snps:
        res = associations.fit_snp_association(
            df,
            outcome="switch_to_b",
            snp_col=snp,
            covariates=["age", "sex"] + [f"PC{i}" for i in range(1, 6)],
            scale_covariates=["age"],
        )
        results.append(res)
    assoc_df = pd.DataFrame(results)
    print(assoc_df[["snp", "n", "OR", "ci_lower", "ci_upper", "p_value"]])
    print()

    print("=== 5. Sensitivity: covariate sets ===")
    cov_sets = {
        "minimal": ["age", "sex"],
        "with_pcs": ["age", "sex"] + [f"PC{i}" for i in range(1, 11)],
    }
    sens = sensitivity.covariate_sensitivity(
        df, outcome="switch_to_b", snp_col=snps[0],
        covariate_sets=cov_sets, scale_covariates=["age"],
    )
    print(sens[["model", "n", "OR", "p_value"]])
    print()

    print("=== 6. PGS association ===")
    # use a simple weighted sum of the two SNPs as a toy PGS
    weights = pd.DataFrame({
        "rsid": snps,
        "effect_allele": ["G", "A"],
        "weight": [0.3, -0.2],
    })
    geno_wide = df[["patient_id"] + snps].rename(columns={s: s for s in snps})
    pgs = polygenic.compute_pgs(geno_wide, weights)
    df_pgs = df.merge(pgs, on="patient_id")
    pgs_res = polygenic.pgs_association(
        df_pgs,
        outcome="switch_to_b",
        pgs_col="pgs_std",
        covariates=["age", "sex"],
        scale_covariates=["age"],
    )
    print(pgs_res)


if __name__ == "__main__":
    main()
