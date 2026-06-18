This sample demonstrates a general workflow I followed during a recent study and  my statistical practice (it is not directly related to the phd direction in river morphology)

Groundwater Potential Validation — Kombolcha, Ethiopia

This is a cleaned, single-script version of the AHP / machine-learning
validation work for the Kombolcha groundwater potential (GWP) map. It
replaces a long, exploratory notebook (many repeated cells, hard-coded
Windows paths, and copy-pasted result values) with one script that runs
start to finish and recomputes every number from the raw data.

What the script does

`gw_validation_pipeline.py` runs two linked validation stages:
Part A — Statistical validation of the AHP map.
The 39 boreholes are grouped into Low / Moderate / High potential based on
their AHP map class, mean measured yield is reported per group, and
Spearman and Kendall correlations are computed between AHP class and
yield. A boxplot of yield by group is saved as a figure.

Part B1 — Random Forest regression + AHP-vs-RF comparison.

A `RandomForestRegressor` predicts borehole yield from the nine
conditioning factors, evaluated with repeated 5-fold cross-validation
(5 splits × 10 repeats) to get a stable R² estimate from only 39 samples.
The model's feature importances are then compared against the original
AHP pairwise-comparison weights (rank correlation + a side-by-side bar
chart), to see whether the data-driven and expert-weighted factor
rankings agree.

Part B2 — Random Forest classification of well presence.

A `RandomForestClassifier` predicts well vs. non-well (`GW_label`) from
the same conditioning factors, using the 78-point presence/pseudo-absence
table (39 real boreholes + 39 generated absence points). It is evaluated
three ways:
a single held-out test split (ROC-AUC, confusion matrix),
ordinary stratified 5-fold cross-validation, and
a spatial cross-validation, where points are grouped into
geographic clusters (KMeans on coordinates) and `GroupKFold` ensures
no fold trains and tests on neighbouring points.
The spatial CV is done with a class-stratified clustering scheme rather
than one KMeans run over everything. A single clustering of all 78 points
groups the real boreholes (which sit near the river/town) and the
synthetic absence points (generated elsewhere) into almost entirely
separate clusters, which breaks `GroupKFold` (some folds end up with only
one class, so ROC-AUC is undefined). Clustering the presence and absence
points separately and pairing same-index clusters into one fold avoids
this while still keeping nearby points together — comparing this score to
the plain stratified CV score shows how much of the apparent accuracy
comes from spatial autocorrelation rather than the conditioning factors
themselves.

Expected data

Two CSV files, with these required columns:
File	Rows	Required columns
`V6_Kombolcha_Factors.csv`	39 (real boreholes)	`Yield_lpers`, `GW_class` (1–5), and the nine `*_RC` conditioning factor columns: `LULC_RC`, `Slope_RC`, `DrainageDensity_RC`, `Soil_RC`, `Geology_RC`, `River_distance_RC`, `Elevation_RC`, `Lineament_density_RC`, `Rainfall_RC`
`GW_ML_Final_table.csv`	78 (39 boreholes + 39 pseudo-absence points)	`GW_label` (1 = well, 0 = non-well), `X_coordinate`, `Y_coordinate`, and the same nine `*_RC` columns
`Borehole_ID` and other identifying columns may be present but are not
used as predictors. Both files are included in `data/` as a working
example.
The normalized AHP weights used in Part B1 (`AHP_WEIGHTS` near the top of
the script) come from the AHP pairwise-comparison matrix computed
separately for the map itself; they are a fixed input here, not something
this script estimates.

How to run it

```bash
pip install -r requirements.txt
python gw_validation_pipeline.py
```
By default the script reads `data/V6_Kombolcha_Factors.csv` and
`data/GW_ML_Final_table.csv`, and writes three figures to `outputs/`. To
point it at different files or output locations:
```bash
python gw_validation_pipeline.py \
    --yield-csv path/to/your_yield_table.csv \
    --presence-csv path/to/your_presence_absence_table.csv \
    --output-dir path/to/output_folder
```
All statistics, cross-validation scores, and feature importances are
printed to the console as the script runs; the three saved figures are:
`partA_yield_by_group_boxplot.png`
`partB1_ahp_vs_rf_importance.png`
`partB2_classification_feature_importance.png`
Notes on sample size
With only 39 boreholes, the regression R² from cross-validation is
unstable (it can be negative), and the classification ROC-AUC is high
in part because the conditioning factors at the 39 boreholes and 39
distinct pseudo-absence points are easy to separate. These numbers should
be read as a methodological demonstration on the current Kombolcha
dataset rather than a final, generalizable accuracy figure.
