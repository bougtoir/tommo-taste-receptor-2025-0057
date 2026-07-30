# taste_drug — Python toolkit for taste-receptor pharmacogenomics

This package provides reusable Python modules for deriving medication-trajectory phenotypes (adherence, persistence, switching) and running candidate-gene association, PGS, and sensitivity analyses for the *TAS2R/TAS1R/SCNN1/OTOP1* taste-receptor pharmacogenomics project (ToMMo / dbTMM).

## Modules

| Module | Purpose |
|---|---|
| `phenotypes` | MPR (`compute_mpr`), persistence (`compute_persistence`), within-class switching (`classify_switch`) from longitudinal prescription data. |
| `surveys` | Two-point survey medication change classification (`classify_survey_change`) for dbTMM baseline/follow-up questionnaires. |
| `associations` | Additive SNP association (`fit_snp_association`), formula interface, stratified, conditional, and interaction tests. |
| `polygenic` | PGS calculation (`compute_pgs`) and nested R² / pseudo-R² comparison (`nested_r2`). |
| `eqtl` | GTEx/eQTL Catalog parsing and coloc input formatting. |
| `sensitivity` | Phenotype-threshold grids, covariate-set comparisons, active-comparator and negative-control wrappers. |
| `causal` | Propensity-score matching/weighting, 2SLS/IV, Wald ratio, and IVW Mendelian randomization for treatment-effect estimation. |
| `ml` | LASSO screening (`lasso_screen`) and random-forest feature importance (`random_forest_importance`) for exploratory genetic determinant detection. |
| `genes` | Taste-receptor gene lists (`TAS1R`, `TAS2R`, `SCNN1`, taste-transduction genes) matching the ToMMo application. |
| `synthetic` | Explicitly simulated data generators for offline development and unit tests. |
| `utils` | Scaling, validation, CI, and weighted Bonferroni helpers. |

## Installation

```bash
cd tommo_taste_receptor_2025-0057
pip install -e .
```

## Quick start

```bash
python examples/example_workflow.py
pytest
```

## Design notes

- All functions work on `pandas.DataFrame` and accept configurable column names.
- The phenotype algorithms follow Cordioli et al. (2024, *Nature Communications*) and Einarsson et al. (2025, *Biol Psychiatry Glob Open Sci*).
- No real dbTMM data are included; use `synthetic` for development and swap in the secure-data extracts in the offline environment.
