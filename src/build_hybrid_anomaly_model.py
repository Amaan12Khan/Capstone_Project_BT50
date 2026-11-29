
from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

ENERGY_FILE = (
    ROOT / "reports" /
    "pm100_energy_anomaly_results.csv"
)

POWER_FILE = (
    ROOT / "reports" /
    "pm100_power_anomaly_results.csv"
)

TEMPORAL_FILE = (
    ROOT / "reports" / "temporal_validation_100" /
    "temporal_features_100_jobs.csv"
)

OUTPUT_DIR = ROOT / "reports" / "hybrid_anomaly"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Component weights.
# Equal weights are used initially to avoid arbitrary
# preference for any one detector.

WORKLOAD_WEIGHT = 1 / 3
POWER_WEIGHT = 1 / 3
TEMPORAL_WEIGHT = 1 / 3

# Temporal features used in the composite.
TEMPORAL_FEATURES = [
    "std_power_w",
    "mad_w",
    "max_to_median_ratio",
    "spike_percentage",
    "maximum_power_w"
]


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLoading anomaly detection results...")

energy = pd.read_csv(ENERGY_FILE)
power = pd.read_csv(POWER_FILE)
temporal = pd.read_csv(TEMPORAL_FILE)

for df in [energy, power, temporal]:
    df["job_id"] = df["job_id"].astype(str)

print("Energy rows:", len(energy))
print("Power rows:", len(power))
print("Temporal rows:", len(temporal))


# ============================================================
# 3. CHECK REQUIRED COLUMNS
# ============================================================

required_energy = [
    "job_id",
    "anomaly_score",
    "anomaly_label"
]

required_power = [
    "job_id",
    "power_anomaly_score",
    "power_anomaly_label"
]

required_temporal = [
    "job_id",
    "is_anomaly"
] + TEMPORAL_FEATURES

for name, df, columns in [
    ("Energy", energy, required_energy),
    ("Power", power, required_power),
    ("Temporal", temporal, required_temporal)
]:

    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} file is missing columns: {missing}"
        )


# ============================================================
# 4. PREPARE AND VALIDATE SCORES
# ============================================================

# Higher Isolation Forest anomaly scores in the existing
# result files represent more anomalous observations.

energy = energy[
    ["job_id", "anomaly_score", "anomaly_label"]
].copy()

power = power[
    ["job_id", "power_anomaly_score", "power_anomaly_label"]
].copy()

temporal = temporal[
    ["job_id", "is_anomaly"] + TEMPORAL_FEATURES
].copy()

# Ensure one row per job in every source.

for name, df in [
    ("Energy", energy),
    ("Power", power),
    ("Temporal", temporal)
]:

    if df["job_id"].duplicated().any():
        raise ValueError(
            f"Duplicate job IDs found in {name} results."
        )

# Convert numerical columns safely.

for col in ["anomaly_score"]:
    energy[col] = pd.to_numeric(
        energy[col], errors="coerce"
    )

power["power_anomaly_score"] = pd.to_numeric(
    power["power_anomaly_score"], errors="coerce"
)

for col in TEMPORAL_FEATURES:
    temporal[col] = pd.to_numeric(
        temporal[col], errors="coerce"
    )


# ============================================================
# 5. MERGE ALL THREE SOURCES
# ============================================================

print("\nMerging job-level results...")

hybrid = energy.merge(
    power,
    on="job_id",
    how="inner",
    validate="one_to_one"
)

hybrid = hybrid.merge(
    temporal,
    on="job_id",
    how="inner",
    validate="one_to_one"
)

print("Common jobs:", len(hybrid))

if len(hybrid) == 0:
    raise RuntimeError(
        "No common job IDs found across the three files."
    )

# The temporal data currently covers only the selected
# matched validation jobs. This output is therefore a
# temporal validation subset, not the complete PM100 dataset.


# ============================================================
# 6. NORMALIZE ISOLATION FOREST SCORES
# ============================================================

print("\nCalculating percentile-rank scores...")

# Calculate ranks across the complete respective detector
# output before restricting to the common temporal subset.

energy_rank = (
    energy.set_index("job_id")["anomaly_score"]
    .rank(pct=True, method="average")
)

power_rank = (
    power.set_index("job_id")["power_anomaly_score"]
    .rank(pct=True, method="average")
)

hybrid["workload_score"] = (
    hybrid["job_id"].map(energy_rank)
)

hybrid["power_score"] = (
    hybrid["job_id"].map(power_rank)
)


# ============================================================
# 7. BUILD TEMPORAL SCORE
# ============================================================

# Rank each temporal feature among the 100 selected jobs.
# This is exploratory because temporal extraction has
# not yet been completed for the full dataset.

temporal_rank_columns = []

for feature in TEMPORAL_FEATURES:

    rank_col = f"{feature}_rank"

    hybrid[rank_col] = hybrid[feature].rank(
        pct=True,
        method="average"
    )

    temporal_rank_columns.append(rank_col)

# Equal-weight average of temporal feature ranks.
# Missing values are not silently replaced with zero.

hybrid["temporal_score"] = hybrid[
    temporal_rank_columns
].mean(axis=1, skipna=True)

hybrid["temporal_feature_count"] = hybrid[
    temporal_rank_columns
].notna().sum(axis=1)

# Require at least three available temporal features.

hybrid.loc[
    hybrid["temporal_feature_count"] < 3,
    "temporal_score"
] = np.nan


# ============================================================
# 8. BUILD HYBRID SCORE
# ============================================================

print("\nCalculating hybrid anomaly score...")

hybrid["hybrid_score"] = (
    WORKLOAD_WEIGHT * hybrid["workload_score"]
    +
    POWER_WEIGHT * hybrid["power_score"]
    +
    TEMPORAL_WEIGHT * hybrid["temporal_score"]
)

hybrid["hybrid_percentile"] = (
    hybrid["hybrid_score"].rank(
        pct=True,
        method="average"
    )
)

# Do not introduce an arbitrary anomaly cutoff.
# Export scores and rankings for further validation.


# ============================================================
# 9. FLAG AGREEMENT ANALYSIS
# ============================================================

hybrid["workload_flag"] = (
    hybrid["anomaly_label"] == -1
)

hybrid["power_flag"] = (
    hybrid["power_anomaly_label"] == -1
)

hybrid["temporal_power_flag"] = (
    hybrid["is_anomaly"].astype(bool)
)

hybrid["detector_agreement_count"] = (
    hybrid["workload_flag"].astype(int)
    +
    hybrid["power_flag"].astype(int)
    +
    hybrid["temporal_power_flag"].astype(int)
)

def agreement_category(row):

    count = row["detector_agreement_count"]

    if count == 3:
        return "All three signals flagged"

    if count == 2:
        return "Two signals flagged"

    if count == 1:
        return "One signal flagged"

    return "No signals flagged"


hybrid["detector_agreement"] = hybrid.apply(
    agreement_category,
    axis=1
)


# ============================================================
# 10. FEATURE CORRELATION
# ============================================================

correlation_columns = [
    "workload_score",
    "power_score",
    "temporal_score",
    "hybrid_score"
]

correlation = hybrid[
    correlation_columns
].corr(method="spearman")

correlation.to_csv(
    OUTPUT_DIR / "hybrid_score_correlation.csv"
)


# ============================================================
# 11. COMPONENT SUMMARY
# ============================================================

summary_rows = []

for col in correlation_columns:

    summary_rows.append({

        "component": col,

        "mean_score": hybrid[col].mean(),

        "median_score": hybrid[col].median(),

        "minimum_score": hybrid[col].min(),

        "maximum_score": hybrid[col].max(),

        "available_jobs": hybrid[col].notna().sum()

    })

component_summary = pd.DataFrame(
    summary_rows
)

component_summary.to_csv(
    OUTPUT_DIR / "hybrid_component_summary.csv",
    index=False
)


# ============================================================
# 12. AGREEMENT SUMMARY
# ============================================================

agreement_summary = (
    hybrid["detector_agreement"]
    .value_counts()
    .rename_axis("agreement")
    .reset_index(name="job_count")
)

agreement_summary.to_csv(
    OUTPUT_DIR / "hybrid_detector_agreement.csv",
    index=False
)


# ============================================================
# 13. SAVE FINAL HYBRID RESULTS
# ============================================================

hybrid = hybrid.sort_values(
    "hybrid_score",
    ascending=False
).reset_index(drop=True)

hybrid["hybrid_rank"] = np.arange(
    1, len(hybrid) + 1
)

hybrid.to_csv(
    OUTPUT_DIR / "hybrid_anomaly_results.csv",
    index=False
)

# Top 20 records for inspection.

hybrid.head(20).to_csv(
    OUTPUT_DIR / "top_20_hybrid_anomalies.csv",
    index=False
)


# ============================================================
# 14. PRINT FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("HYBRID ANOMALY DETECTION COMPLETE")
print("=" * 65)

print("\nJobs evaluated:", len(hybrid))

print("\nComponent score summary:")

print(
    component_summary.to_string(index=False)
)

print("\nDetector agreement:")

print(
    agreement_summary.to_string(index=False)
)

print("\nTop 10 hybrid anomaly candidates:")

print(
    hybrid[
        [
            "job_id",
            "workload_score",
            "power_score",
            "temporal_score",
            "hybrid_score",
            "detector_agreement"
        ]
    ].head(10).to_string(index=False)
)

print("\nSpearman score correlation:")

print(correlation.round(4))

print("\nSaved files:")

print(OUTPUT_DIR)

print("\n1. hybrid_anomaly_results.csv")
print("2. top_20_hybrid_anomalies.csv")
print("3. hybrid_component_summary.csv")
print("4. hybrid_detector_agreement.csv")
print("5. hybrid_score_correlation.csv")

print("\nExperiment finished successfully.")
