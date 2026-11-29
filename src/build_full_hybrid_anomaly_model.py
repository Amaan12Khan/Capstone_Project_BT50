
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
    ROOT / "reports" / "full_temporal_features" /
    "pm100_temporal_features_all.csv"
)

OUTPUT_DIR = (
    ROOT / "reports" / "full_hybrid_anomaly"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Initial equal component weights.
WORKLOAD_WEIGHT = 1 / 3
POWER_WEIGHT = 1 / 3
TEMPORAL_WEIGHT = 1 / 3

# Temporal features selected from the previous analysis.
TEMPORAL_FEATURES = [
    "std_power_w",
    "mad_w",
    "max_to_median_ratio",
    "spike_percentage",
    "maximum_power_w"
]

MINIMUM_TEMPORAL_SAMPLES = 3


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLoading full PM100 datasets...")

energy = pd.read_csv(ENERGY_FILE)
power = pd.read_csv(POWER_FILE)
temporal = pd.read_csv(TEMPORAL_FILE)

for df in [energy, power, temporal]:
    df["job_id"] = df["job_id"].astype(str)

print("Energy jobs:", len(energy))
print("Power jobs:", len(power))
print("Temporal jobs:", len(temporal))


# ============================================================
# 3. VALIDATE REQUIRED COLUMNS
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
    "sample_count",
    "threshold_method"
] + TEMPORAL_FEATURES

for name, df, required in [
    ("Energy", energy, required_energy),
    ("Power", power, required_power),
    ("Temporal", temporal, required_temporal)
]:

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} file missing columns: {missing}"
        )

# Verify unique IDs.

for name, df in [
    ("Energy", energy),
    ("Power", power),
    ("Temporal", temporal)
]:

    if df["job_id"].duplicated().any():
        raise ValueError(
            f"Duplicate job IDs in {name} data."
        )


# ============================================================
# 4. PREPARE DATA
# ============================================================

energy = energy[
    [
        "job_id",
        "anomaly_score",
        "anomaly_label",
        "anomaly_status"
    ]
].copy()

power = power[
    [
        "job_id",
        "power_anomaly_score",
        "power_anomaly_label",
        "power_anomaly_status"
    ]
].copy()

temporal_columns = [
    "job_id",
    "sample_count",
    "threshold_method"
] + TEMPORAL_FEATURES

temporal = temporal[
    temporal_columns
].copy()

for col in [
    "anomaly_score"
]:
    energy[col] = pd.to_numeric(
        energy[col], errors="coerce"
    )

power["power_anomaly_score"] = pd.to_numeric(
    power["power_anomaly_score"],
    errors="coerce"
)

temporal["sample_count"] = pd.to_numeric(
    temporal["sample_count"],
    errors="coerce"
)

for col in TEMPORAL_FEATURES:
    temporal[col] = pd.to_numeric(
        temporal[col],
        errors="coerce"
    )


# ============================================================
# 5. MERGE ALL JOBS
# ============================================================

print("\nMerging all three datasets...")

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
        "No common jobs found."
    )

if len(hybrid) != len(energy):
    print(
        "WARNING: Some energy candidate jobs "
        "are missing from the merged data."
    )


# ============================================================
# 6. NORMALIZE WORKLOAD AND POWER SCORES
# ============================================================

print("\nNormalizing Isolation Forest scores...")

# Higher original anomaly scores indicate more anomalous
# observations in these existing result files.

hybrid["workload_score"] = (
    hybrid["anomaly_score"].rank(
        pct=True,
        method="average"
    )
)

hybrid["power_score"] = (
    hybrid["power_anomaly_score"].rank(
        pct=True,
        method="average"
    )
)


# ============================================================
# 7. TEMPORAL ELIGIBILITY
# ============================================================

print("\nChecking temporal data eligibility...")

# A job must have at least three readings and a usable
# MAD or IQR threshold to receive a temporal score.

hybrid["temporal_eligible"] = (
    (hybrid["sample_count"] >= MINIMUM_TEMPORAL_SAMPLES)
    &
    (hybrid["threshold_method"].isin(["MAD", "IQR"]))
)

print(
    "Temporally eligible jobs:",
    int(hybrid["temporal_eligible"].sum())
)

print(
    "Jobs without temporal score:",
    int((~hybrid["temporal_eligible"]).sum())
)


# ============================================================
# 8. TEMPORAL FEATURE RANKING
# ============================================================

print("\nCalculating temporal feature ranks...")

temporal_rank_columns = []

eligible_mask = hybrid["temporal_eligible"]

for feature in TEMPORAL_FEATURES:

    rank_col = f"{feature}_rank"

    hybrid[rank_col] = np.nan

    valid_mask = (
        eligible_mask
        & hybrid[feature].notna()
        & np.isfinite(hybrid[feature])
    )

    hybrid.loc[valid_mask, rank_col] = (
        hybrid.loc[valid_mask, feature]
        .rank(
            pct=True,
            method="average"
        )
    )

    temporal_rank_columns.append(rank_col)


# Average available temporal feature ranks.

hybrid["temporal_feature_count"] = (
    hybrid[temporal_rank_columns]
    .notna()
    .sum(axis=1)
)

hybrid["temporal_score"] = (
    hybrid[temporal_rank_columns]
    .mean(axis=1, skipna=True)
)

# Require at least three valid temporal features.

hybrid.loc[
    hybrid["temporal_feature_count"] < 3,
    "temporal_score"
] = np.nan

# Ensure jobs without sufficient temporal information
# do not receive a temporal score.

hybrid.loc[
    ~eligible_mask,
    "temporal_score"
] = np.nan


# ============================================================
# 9. BUILD WEIGHTED HYBRID SCORE
# ============================================================

print("\nCalculating full hybrid scores...")

# Calculate the weighted sum using only available
# components, then divide by their available total weight.
#
# Jobs with all three scores:
# 1/3 workload + 1/3 power + 1/3 temporal
#
# Jobs without temporal information:
# 1/2 workload + 1/2 power

hybrid["available_weight"] = (
    WORKLOAD_WEIGHT * hybrid["workload_score"].notna()
    +
    POWER_WEIGHT * hybrid["power_score"].notna()
    +
    TEMPORAL_WEIGHT * hybrid["temporal_score"].notna()
)

hybrid["hybrid_score"] = (
    WORKLOAD_WEIGHT * hybrid["workload_score"].fillna(0)
    +
    POWER_WEIGHT * hybrid["power_score"].fillna(0)
    +
    TEMPORAL_WEIGHT * hybrid["temporal_score"].fillna(0)
) / hybrid["available_weight"]

hybrid["hybrid_percentile"] = (
    hybrid["hybrid_score"].rank(
        pct=True,
        method="average"
    )
)


# ============================================================
# 10. DETECTOR FLAGS AND AGREEMENT
# ============================================================

hybrid["workload_flag"] = (
    hybrid["anomaly_label"] == -1
)

hybrid["power_flag"] = (
    hybrid["power_anomaly_label"] == -1
)

hybrid["temporal_available"] = (
    hybrid["temporal_score"].notna()
)

# Do not treat missing temporal information as normal.
# Use a separate availability-aware agreement count.

hybrid["detector_agreement_count"] = (
    hybrid["workload_flag"].astype(int)
    +
    hybrid["power_flag"].astype(int)
    +
    (
        hybrid["temporal_available"]
        & (hybrid["temporal_score"] >= 0.98)
    ).astype(int)
)

def agreement_category(row):

    count = row["detector_agreement_count"]

    if count == 3:
        return "Three signals"

    if count == 2:
        return "Two signals"

    if count == 1:
        return "One signal"

    return "No signals"


hybrid["detector_agreement"] = hybrid.apply(
    agreement_category,
    axis=1
)


# ============================================================
# 11. SAVE TEMPORAL COVERAGE SUMMARY
# ============================================================

coverage_summary = pd.DataFrame({

    "category": [
        "Total jobs",
        "Temporally eligible jobs",
        "Jobs without temporal score",
        "Jobs with MAD threshold",
        "Jobs with IQR threshold",
        "Jobs with no measurable variability"
    ],

    "job_count": [
        len(hybrid),
        int(hybrid["temporal_score"].notna().sum()),
        int(hybrid["temporal_score"].isna().sum()),
        int((hybrid["threshold_method"] == "MAD").sum()),
        int((hybrid["threshold_method"] == "IQR").sum()),
        int(
            (
                hybrid["threshold_method"]
                == "No measurable variability"
            ).sum()
        )
    ]

})

coverage_summary["percentage"] = (
    coverage_summary["job_count"]
    / len(hybrid) * 100
)

coverage_summary.to_csv(
    OUTPUT_DIR / "temporal_coverage_summary.csv",
    index=False
)


# ============================================================
# 12. COMPONENT SUMMARY
# ============================================================

component_columns = [
    "workload_score",
    "power_score",
    "temporal_score",
    "hybrid_score"
]

component_rows = []

for col in component_columns:

    component_rows.append({

        "component": col,

        "mean_score": hybrid[col].mean(),

        "median_score": hybrid[col].median(),

        "minimum_score": hybrid[col].min(),

        "maximum_score": hybrid[col].max(),

        "available_jobs": hybrid[col].notna().sum()

    })

component_summary = pd.DataFrame(
    component_rows
)

component_summary.to_csv(
    OUTPUT_DIR / "hybrid_component_summary.csv",
    index=False
)


# ============================================================
# 13. SCORE CORRELATION
# ============================================================

correlation = hybrid[
    component_columns
].corr(method="spearman")

correlation.to_csv(
    OUTPUT_DIR / "hybrid_score_correlation.csv"
)


# ============================================================
# 14. AGREEMENT SUMMARY
# ============================================================

agreement_summary = (
    hybrid["detector_agreement"]
    .value_counts()
    .rename_axis("agreement")
    .reset_index(name="job_count")
)

agreement_summary["percentage"] = (
    agreement_summary["job_count"]
    / len(hybrid) * 100
)

agreement_summary.to_csv(
    OUTPUT_DIR / "hybrid_detector_agreement.csv",
    index=False
)


# ============================================================
# 15. SAVE FULL RESULTS
# ============================================================

hybrid = hybrid.sort_values(
    "hybrid_score",
    ascending=False
).reset_index(drop=True)

hybrid["hybrid_rank"] = np.arange(
    1, len(hybrid) + 1
)

hybrid.to_csv(
    OUTPUT_DIR / "full_hybrid_anomaly_results.csv",
    index=False
)

hybrid.head(100).to_csv(
    OUTPUT_DIR / "top_100_hybrid_anomalies.csv",
    index=False
)


# ============================================================
# 16. FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("FULL PM100 HYBRID ANOMALY MODEL COMPLETE")
print("=" * 65)

print("\nJobs evaluated:", len(hybrid))

print("\nTemporal coverage:")

print(
    coverage_summary.to_string(index=False)
)

print("\nComponent score summary:")

print(
    component_summary.round(5).to_string(index=False)
)

print("\nDetector agreement:")

print(
    agreement_summary.to_string(index=False)
)

print("\nSpearman correlation:")

print(
    correlation.round(4)
)

print("\nTop 10 hybrid candidates:")

print(
    hybrid[
        [
            "job_id",
            "workload_score",
            "power_score",
            "temporal_score",
            "hybrid_score",
            "temporal_available",
            "detector_agreement"
        ]
    ].head(10).to_string(index=False)
)

print("\nSaved files:")

print(OUTPUT_DIR)

print("1. full_hybrid_anomaly_results.csv")
print("2. top_100_hybrid_anomalies.csv")
print("3. hybrid_component_summary.csv")
print("4. hybrid_score_correlation.csv")
print("5. hybrid_detector_agreement.csv")
print("6. temporal_coverage_summary.csv")

print("\nExperiment completed successfully.")
