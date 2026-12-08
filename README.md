# Groundwater Potential Validation — Kombolcha, Ethiopia

This repository contains the validation workflow for the groundwater potential (GWP) map of
Kombolcha, Ethiopia, developed in a Wollo University research project I led as Principal
Investigator. It is a cleaned, single-script version of the AHP / machine-learning validation
work. It replaces a long exploratory notebook with one script that runs start to finish and
recomputes every number from the raw data.

## What the script does

`gw_validation_pipeline.py` runs two linked validation stages.

**Part A — Statistical validation of the AHP map.**
The 39 boreholes are grouped into Low / Moderate / High potential based on their AHP map class.
The script reports mean measured yield per group and computes Spearman and Kendall correlations
between AHP class and yield. A boxplot of yield by group is saved as a figure.

**Part B1 — Random Forest regression and AHP-vs-RF comparison.**
A `RandomForestRegressor` predicts borehole yield from the nine conditioning factors, evaluated
with repeated 5-fold cross-validation (5 splits × 10 repeats) to get a stable R² estimate from
only 39 samples. The model's feature importances are then compared with the AHP
pairwise-comparison weights (rank correlation and a side-by-side bar chart) to see whether the
data-driven and expert-weighted factor rankings agree.

**Part B2 — Random Forest classification of well presence.**
A `RandomForestClassifier` predicts well vs. non-well (`GW_label`) from the same conditioning
factors, using a 78-point presence/pseudo-absence table (39 boreholes + 39 generated absence
points). It is evaluated three ways:

- a single held-out test split (ROC-AUC, confusion matrix)
- ordinary stratified 5-fold cross-validation
- spatial cross-validation, where points are grouped into geographic clusters (KMeans on
  coordinates) and `GroupKFold` keeps neighbouring points out of the same train/test split

The spatial CV uses a class-stratified clustering scheme. A single KMeans run over all 78 points
puts the real boreholes (near the river and town) and the absence points (generated elsewhere)
into almost entirely separate clusters, so some folds end up with only one class and ROC-AUC
cannot be computed. Clustering presence and absence points separately and pairing same-index
clusters into one fold solves this while still keeping nearby points together. Comparing this
score with the ordinary stratified CV score shows how much of the apparent accuracy comes from
spatial autocorrelation rather than from the conditioning factors themselves.

## Results on the included data

| Check | Result |
|---|---|
| AHP class vs. borehole yield, Spearman ρ | 0.512 (p < 0.001) |
| AHP class vs. borehole yield, Kendall τ | 0.435 (p = 0.001) |
| Well presence, stratified 5-fold CV ROC-AUC | 0.997 |
| Well presence, spatial CV ROC-AUC | 0.964 (± 0.062) |

## Data

Two CSV files are included in `data/` as a working example.

| File | Rows | Required columns |
|---|---|---|
| `V6_Kombolcha_Factors.csv` | 39 (real boreholes) | `Yield_lpers`, `GW_class` (1–5), and the nine `*_RC` factor columns: `LULC_RC`, `Slope_RC`, `DrainageDensity_RC`, `Soil_RC`, `Geology_RC`, `River_distance_RC`, `Elevation_RC`, `Lineament_density_RC`, `Rainfall_RC` |
| `GW_ML_Final_table.csv` | 78 (39 boreholes + 39 pseudo-absence points) | `GW_label` (1 = well, 0 = non-well), `X_coordinate`, `Y_coordinate`, and the same nine `*_RC` columns |

`Borehole_ID` and other identifying columns may be present but are not used as predictors.

The normalized AHP weights used in Part B1 (`AHP_WEIGHTS` near the top of the script) come from
the AHP pairwise-comparison matrix computed separately for the map itself; they are a fixed
input here.

## How to run it

```bash
pip install -r requirements.txt
python gw_validation_pipeline.py
```

By default the script reads `data/V6_Kombolcha_Factors.csv` and `data/GW_ML_Final_table.csv`
and writes three figures to `outputs/`. To use other files or output locations:

```bash
python gw_validation_pipeline.py \
    --yield-csv path/to/your_yield_table.csv \
    --presence-csv path/to/your_presence_absence_table.csv \
    --output-dir path/to/output_folder
```

All statistics, cross-validation scores and feature importances are printed to the console.
The saved figures are:

- `partA_yield_by_group_boxplot.png`
- `partB1_ahp_vs_rf_importance.png`
- `partB2_classification_feature_importance.png`

## Notes on sample size

With only 39 boreholes, the regression R² from cross-validation is unstable (it can be
negative), and the classification ROC-AUC is high partly because the conditioning factors at
the 39 boreholes and the 39 pseudo-absence points are easy to separate. These numbers should be
read as a methodological demonstration on the current Kombolcha dataset rather than a final,
generalizable accuracy figure.
