"""
gw_validation_pipeline.py
==========================

Statistical and machine-learning validation of an AHP-based groundwater
potential (GWP) map for the Kombolcha area, Ethiopia.

The pipeline has two parts:

  PART A - Statistical validation of the AHP-based GWP map
           (Spearman / Kendall correlation between map class and
           measured borehole yield, plus a boxplot of yield by class).

  PART B - Machine-learning validation / refinement
           B1. Random Forest regression of yield on conditioning factors,
               cross-validated with repeated k-fold, and a comparison of
               RF feature importance against the original AHP weights.
           B2. Random Forest classification of well / non-well presence,
               evaluated with a held-out test set, stratified k-fold CV,
               and a spatial cross-validation (KMeans clusters used as
               GroupKFold groups) to check that scores are not inflated
               by spatial autocorrelation.

Run `python gw_validation_pipeline.py --help` for usage, or see README.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # safe for headless / script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import (
    GroupKFold,
    RepeatedKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)

RANDOM_STATE = 42

# Conditioning factors used as predictors throughout (reclassified /
# scored layers, identical column names in both input tables).
CONDITIONING_FACTORS = [
    "LULC_RC",
    "Slope_RC",
    "DrainageDensity_RC",
    "Soil_RC",
    "Geology_RC",
    "River_distance_RC",
    "Elevation_RC",
    "Lineament_density_RC",
    "Rainfall_RC",
]

# Collapse the 5-class AHP map into 3 interpretable groups.
GW_CLASS_TO_GROUP = {1: "Low", 2: "Low", 3: "Moderate", 4: "High", 5: "High"}

# Final normalized AHP pairwise-comparison weights (saaty AHP, computed
# outside this script from the factor weighting matrix). These are a
# fixed model input, not something this script estimates, so they are
# recorded here as a constant for the AHP-vs-RF comparison in Part B1.
AHP_WEIGHTS = pd.Series(
    {
        "Geology_RC": 0.244278,
        "Slope_RC": 0.208694,
        "Elevation_RC": 0.188023,
        "River_distance_RC": 0.182249,
        "LULC_RC": 0.070988,
        "Soil_RC": 0.027112,
        "Lineament_density_RC": 0.026639,
        "Rainfall_RC": 0.026385,
        "DrainageDensity_RC": 0.025633,
    }
)


# --------------------------------------------------------------------------
# Part A: statistical validation of the AHP map against borehole yield
# --------------------------------------------------------------------------

def load_yield_table(path: Path) -> pd.DataFrame:
    """Load the borehole table that carries both Yield_lpers and GW_class.

    Expected columns include, at minimum: Yield_lpers, GW_class, and the
    nine *_RC conditioning factor columns.
    """
    df = pd.read_csv(path)
    required = {"Yield_lpers", "GW_class", *CONDITIONING_FACTORS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing expected columns: {sorted(missing)}")
    df["GW_group"] = df["GW_class"].map(GW_CLASS_TO_GROUP)
    return df


def run_part_a(df: pd.DataFrame, output_dir: Path) -> dict:
    """Spearman/Kendall correlation of AHP class vs. yield, plus boxplot."""
    print("\n=== PART A: Statistical validation of the AHP-based GWP map ===")

    mean_yield_by_group = df.groupby("GW_group")["Yield_lpers"].mean()
    print("\nMean borehole yield (l/s) by GWP group:")
    print(mean_yield_by_group.to_string())

    rho, rho_p = spearmanr(df["GW_class"], df["Yield_lpers"])
    tau, tau_p = kendalltau(df["GW_class"], df["Yield_lpers"])
    print(f"\nSpearman rho = {rho:.3f} (p = {rho_p:.4f})")
    print(f"Kendall tau  = {tau:.3f} (p = {tau_p:.4f})")

    fig, ax = plt.subplots(figsize=(6, 4))
    df.boxplot(column="Yield_lpers", by="GW_group", ax=ax)
    ax.set_xlabel("Groundwater potential group")
    ax.set_ylabel("Borehole yield (l/s)")
    ax.set_title("Borehole yield by AHP groundwater potential group")
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(output_dir / "partA_yield_by_group_boxplot.png", dpi=300)
    plt.close(fig)

    return {
        "mean_yield_by_group": mean_yield_by_group,
        "spearman_rho": rho,
        "spearman_p": rho_p,
        "kendall_tau": tau,
        "kendall_p": tau_p,
    }


# --------------------------------------------------------------------------
# Part B1: Random Forest regression on yield + AHP-vs-RF comparison
# --------------------------------------------------------------------------

def run_part_b1_regression(df: pd.DataFrame, output_dir: Path) -> dict:
    """RF regression of yield on conditioning factors, with repeated CV."""
    print("\n=== PART B1: Random Forest regression on borehole yield ===")

    X = df[CONDITIONING_FACTORS]
    y = df["Yield_lpers"]

    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
    )

    cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
    r2_scores = cross_val_score(rf, X, y, cv=cv, scoring="r2")
    print(f"\nRepeated 5-fold CV (10 repeats), n = {len(y)}")
    print(f"Mean R^2 = {r2_scores.mean():.3f} (std = {r2_scores.std():.3f})")

    # Fit on all data to extract feature importance for the AHP comparison.
    rf.fit(X, y)
    rf_importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(
        ascending=False
    )
    print("\nRandom Forest feature importance (fit on full sample):")
    print(rf_importance.to_string())

    compare_ahp_vs_rf(rf_importance, output_dir)

    return {"r2_scores": r2_scores, "rf_importance": rf_importance}


def compare_ahp_vs_rf(rf_importance: pd.Series, output_dir: Path) -> None:
    """Compare the fixed AHP weights against data-driven RF importance."""
    print("\n--- AHP weights vs. Random Forest importance ---")

    compare = pd.DataFrame({"AHP": AHP_WEIGHTS, "RF": rf_importance}).dropna()
    compare["AHP_rank"] = compare["AHP"].rank(ascending=False)
    compare["RF_rank"] = compare["RF"].rank(ascending=False)
    print(compare.to_string(float_format=lambda v: f"{v:.3f}"))

    rho, p = spearmanr(compare["AHP_rank"], compare["RF_rank"])
    print(f"\nSpearman rho between AHP rank and RF rank = {rho:.3f} (p = {p:.4f})")

    factors_sorted = compare.sort_values("AHP", ascending=False)
    x = np.arange(len(factors_sorted))
    width = 0.4

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width / 2, factors_sorted["AHP"], width, label="AHP weight")
    ax.bar(x + width / 2, factors_sorted["RF"], width, label="RF importance")
    ax.set_xticks(x)
    ax.set_xticklabels(factors_sorted.index, rotation=45, ha="right")
    ax.set_ylabel("Normalized weight / importance")
    ax.set_title("AHP weights vs. Random Forest feature importance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "partB1_ahp_vs_rf_importance.png", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------
# Part B2: Random Forest classification of well / non-well presence
# --------------------------------------------------------------------------

def load_presence_absence_table(path: Path) -> pd.DataFrame:
    """Load the 78-row presence/absence table used for classification.

    39 rows are real boreholes (GW_label = 1) and 39 are pseudo-absence
    points (GW_label = 0) generated at locations distinct from the
    boreholes, giving a balanced binary classification dataset.
    """
    df = pd.read_csv(path)
    required = {"GW_label", "X_coordinate", "Y_coordinate", *CONDITIONING_FACTORS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing expected columns: {sorted(missing)}")
    return df


def run_part_b2_classification(df: pd.DataFrame, output_dir: Path) -> dict:
    """RF classification with a held-out split, stratified CV, and spatial CV."""
    print("\n=== PART B2: Random Forest classification of well presence ===")

    X = df[CONDITIONING_FACTORS]
    y = df["GW_label"]

    # --- held-out train/test split -------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE
    )

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    rf.fit(X_train, y_train)

    y_prob = rf.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, y_prob)
    y_pred = rf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nHeld-out test set (n = {len(y_test)}): ROC-AUC = {test_auc:.3f}")
    print(f"Confusion matrix [[TN FP] [FN TP]]:\n{cm}")

    # --- non-spatial stratified k-fold CV (whole dataset) ----------------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_auc = cross_val_score(rf, X, y, cv=skf, scoring="roc_auc")
    print(f"\nStratified 5-fold CV ROC-AUC: mean = {cv_auc.mean():.3f} "
          f"(std = {cv_auc.std():.3f})")

    # --- spatial CV: cluster coordinates, then GroupKFold by cluster ----
    #
    # A single KMeans run over all 78 points does not work here: the 39
    # real boreholes sit close to the river/town while the 39 pseudo-
    # absence points were generated elsewhere, so a plain spatial
    # clustering of coordinates separates the two classes almost
    # perfectly. Some GroupKFold folds then contain only one class and
    # ROC-AUC is undefined. This is itself a useful diagnostic: it shows
    # that presence and pseudo-absence points are not geographically
    # interspersed, so naive coordinate clustering is not a valid spatial
    # blocking scheme for this dataset.
    #
    # Instead, presence and absence points are clustered *separately*
    # into the same number of sub-regions, and clusters with the same
    # index are paired into one spatial block. Each fold then withholds
    # one geographic sub-region of boreholes and one of pseudo-absence
    # points together, which still respects spatial blocking (nearby
    # points stay together) while keeping both classes in every fold.
    n_clusters = 4
    spatial_group = np.empty(len(df), dtype=int)
    for label_value in (0, 1):
        mask = (y == label_value).to_numpy()
        coords = df.loc[mask, ["X_coordinate", "Y_coordinate"]]
        spatial_group[mask] = KMeans(
            n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10
        ).fit_predict(coords)

    print(f"\nClass-stratified spatial groups (k={n_clusters} per class) vs. label crosstab:")
    print(pd.crosstab(spatial_group, y).to_string())

    gkf = GroupKFold(n_splits=n_clusters)
    spatial_auc = cross_val_score(
        rf, X, y, cv=gkf, groups=spatial_group, scoring="roc_auc"
    )
    print(f"\nSpatial CV (GroupKFold on class-stratified clusters) ROC-AUC: "
          f"mean = {spatial_auc.mean():.3f} (std = {spatial_auc.std():.3f})")
    print(
        "Comparing this to the non-spatial stratified CV score above shows "
        "how much of the apparent skill depends on nearby training/test "
        "points sharing similar conditioning-factor values, rather than on "
        "a genuinely transferable relationship."
    )

    # --- feature importance on the full classification sample ----------
    rf_full = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    rf_full.fit(X, y)
    importance = pd.Series(rf_full.feature_importances_, index=X.columns).sort_values(
        ascending=False
    )
    print("\nRandom Forest feature importance (classification, full sample):")
    print(importance.to_string())

    fig, ax = plt.subplots(figsize=(7, 5))
    importance.sort_values().plot(kind="barh", ax=ax)
    ax.set_xlabel("Relative importance")
    ax.set_ylabel("Conditioning factor")
    ax.set_title("RF feature importance for well/non-well classification")
    fig.tight_layout()
    fig.savefig(output_dir / "partB2_classification_feature_importance.png", dpi=300)
    plt.close(fig)

    return {
        "test_auc": test_auc,
        "confusion_matrix": cm,
        "stratified_cv_auc": cv_auc,
        "spatial_cv_auc": spatial_auc,
        "feature_importance": importance,
    }


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yield-csv",
        type=Path,
        default=Path("data/V6_Kombolcha_Factors.csv"),
        help="CSV with Yield_lpers + GW_class + conditioning factors (39 boreholes).",
    )
    parser.add_argument(
        "--presence-csv",
        type=Path,
        default=Path("data/GW_ML_Final_table.csv"),
        help="CSV with GW_label + conditioning factors (78 presence/absence points).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where figures are written.",
    )
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    yield_df = load_yield_table(args.yield_csv)
    presence_df = load_presence_absence_table(args.presence_csv)

    run_part_a(yield_df, args.output_dir)
    run_part_b1_regression(yield_df, args.output_dir)
    run_part_b2_classification(presence_df, args.output_dir)

    print(f"\nAll figures written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
