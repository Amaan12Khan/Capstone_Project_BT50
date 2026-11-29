from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

ENERGY_FILE = ROOT / "reports" / "pm100_energy_anomaly_results.csv"
POWER_FILE = ROOT / "reports" / "pm100_power_anomaly_results.csv"
TEMPORAL_FILE = (
    ROOT / "reports" / "full_temporal_features"
    / "pm100_temporal_features_all.csv"
)

OUTPUT_DIR = ROOT / "reports" / "hybrid_anomaly_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_PERCENT = 0.02
RANDOM_SEED = 42

# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------
def find_column(df, possible_names, description):
    for name in possible_names:
        if name in df.columns:
            return name

    raise ValueError(
        f"Could not find {description}. "
        f"Tried: {possible_names}\n"
        f"Available columns: {list(df.columns)}"
    )


def percentile_rank(series):
    """
    Higher input values receive higher percentile ranks.
    Ties receive average ranks.
    """
    values = pd.to_numeric(series, errors="coerce")
    return values.rank(method="average", pct=True)


def save_csv(df, filename):
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False)
    print(f"Saved: {path}")


# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------
print("\nLoading anomaly detection results...")

for file in [ENERGY_FILE, POWER_FILE, TEMPORAL_FILE]:
    if not file.exists():
        raise FileNotFoundError(f"Required file not found: {file}")

energy = pd.read_csv(ENERGY_FILE)
power = pd.read_csv(POWER_FILE)
temporal = pd.read_csv(TEMPORAL_FILE)

print("Energy data shape:", energy.shape)
print("Power data shape:", power.shape)
print("Temporal data shape:", temporal.shape)

# Identify score columns
energy_score_col = find_column(
    energy,
    ["anomaly_score"],
    "workload-energy anomaly score"
)

power_score_col = find_column(
    power,
    ["power_anomaly_score"],
    "power anomaly score"
)

# Confirm required columns
for name, df in [
    ("Energy", energy),
    ("Power", power),
    ("Temporal", temporal),
]:
    if "job_id" not in df.columns:
        raise ValueError(f"'job_id' is missing from {name} data.")

# Keep only required columns from each source
energy = energy[["job_id", energy_score_col]].copy()
power = power[["job_id", power_score_col]].copy()

energy.rename(
    columns={energy_score_col: "workload_raw_score"},
    inplace=True
)

power.rename(
    columns={power_score_col: "power_raw_score"},
    inplace=True
)

# Prevent accidental many-to-many joins
for name, df in [
    ("Energy", energy),
    ("Power", power),
    ("Temporal", temporal),
]:
    if df["job_id"].duplicated().any():
        raise ValueError(
            f"Duplicate job_id values found in {name} data. "
            "Resolve duplicates before merging."
        )

# ---------------------------------------------------------
# 2. MERGE ALL THREE COMPONENTS
# ---------------------------------------------------------
print("\nMerging datasets...")

df = energy.merge(power, on="job_id", how="inner")
df = df.merge(temporal, on="job_id", how="inner")

print("Merged shape:", df.shape)

if df.empty:
    raise ValueError("The merged dataset is empty.")

# ---------------------------------------------------------
# 3. NORMALIZE WORKLOAD AND POWER SCORES
# ---------------------------------------------------------
print("\nCalculating percentile ranks...")

df["workload_score"] = percentile_rank(
    df["workload_raw_score"]
)

df["power_score"] = percentile_rank(
    df["power_raw_score"]
)

# ---------------------------------------------------------
# 4. BUILD TEMPORAL SCORE
# ---------------------------------------------------------
print("\nBuilding temporal component...")

temporal_features = [
    "std_power_w",
    "mad_w",
    "max_to_median_ratio",
    "spike_percentage",
]

missing_features = [
    col for col in temporal_features
    if col not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing temporal features: {missing_features}"
    )

# Convert temporal features to numeric
for col in temporal_features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Higher values indicate more unusual variability or peaks.
# Rank each feature across the complete merged population.
for col in temporal_features:
    rank_col = f"{col}_rank"
    df[rank_col] = percentile_rank(df[col])

# Spike percentage may be unavailable when no threshold
# could be calculated. Use neutral rank 0.5 for missing values.
df["spike_rank_missing"] = df["spike_percentage_rank"].isna()

df["spike_percentage_rank"] = (
    df["spike_percentage_rank"].fillna(0.5)
)

temporal_rank_columns = [
    "std_power_w_rank",
    "mad_w_rank",
    "max_to_median_ratio_rank",
    "spike_percentage_rank",
]

# Same four-feature formula for every job
df["temporal_score"] = df[temporal_rank_columns].mean(axis=1)

# Separate quality/availability indicators
if "threshold_method" in df.columns:
    df["no_measurable_variability"] = (
        df["threshold_method"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("no measurable variability")
    )
else:
    df["no_measurable_variability"] = False

# ---------------------------------------------------------
# 5. BUILD CONSISTENT HYBRID SCORE
# ---------------------------------------------------------
print("\nCalculating final hybrid scores...")

# Equal weights, applied to every job
df["hybrid_score"] = (
    df["workload_score"] / 3
    + df["power_score"] / 3
    + df["temporal_score"] / 3
)

# Rank the final score across all jobs
df["hybrid_percentile"] = percentile_rank(
    df["hybrid_score"]
)

# ---------------------------------------------------------
# 6. COMPONENT TOP-2% FLAGS
# ---------------------------------------------------------
print("\nComparing top 2% groups...")

df["workload_top_2pct"] = (
    df["workload_score"] >= 1 - TOP_PERCENT
)

df["power_top_2pct"] = (
    df["power_score"] >= 1 - TOP_PERCENT
)

df["temporal_top_2pct"] = (
    df["temporal_score"] >= 1 - TOP_PERCENT
)

df["hybrid_top_2pct"] = (
    df["hybrid_percentile"] >= 1 - TOP_PERCENT
)

# Count how many component top-2% groups flag each job
df["component_top_2pct_count"] = (
    df[
        [
            "workload_top_2pct",
            "power_top_2pct",
            "temporal_top_2pct",
        ]
    ].sum(axis=1)
)

# ---------------------------------------------------------
# 7. SAVE MAIN RESULTS
# ---------------------------------------------------------
df = df.sort_values(
    "hybrid_score",
    ascending=False
).reset_index(drop=True)

save_csv(
    df,
    "hybrid_anomaly_results_v2.csv"
)

save_csv(
    df.head(100),
    "top_100_hybrid_anomalies_v2.csv"
)

# ---------------------------------------------------------
# 8. COMPONENT SUMMARY
# ---------------------------------------------------------
summary_rows = []

components = [
    "workload_score",
    "power_score",
    "temporal_score",
    "hybrid_score",
]

for component in components:
    values = df[component]

    summary_rows.append({
        "component": component,
        "count": int(values.notna().sum()),
        "mean": values.mean(),
        "median": values.median(),
        "std": values.std(),
        "minimum": values.min(),
        "maximum": values.max(),
    })

component_summary = pd.DataFrame(summary_rows)

save_csv(
    component_summary,
    "hybrid_component_summary_v2.csv"
)

# ---------------------------------------------------------
# 9. TOP-2% OVERLAP ANALYSIS
# ---------------------------------------------------------
flag_columns = [
    "workload_top_2pct",
    "power_top_2pct",
    "temporal_top_2pct",
    "hybrid_top_2pct",
]

overlap_rows = []

for component in flag_columns:
    selected = df[df[component]]

    overlap_rows.append({
        "component": component,
        "flagged_jobs": len(selected),
        "percentage_of_population": (
            len(selected) / len(df) * 100
        ),
        "also_in_hybrid_top_2pct": int(
            selected["hybrid_top_2pct"].sum()
        ),
    })

overlap_summary = pd.DataFrame(overlap_rows)

save_csv(
    overlap_summary,
    "top_2pct_overlap_v2.csv"
)

# Pairwise overlap counts
pairwise_rows = []

for first in flag_columns:
    for second in flag_columns:
        pairwise_rows.append({
            "component_1": first,
            "component_2": second,
            "overlap_count": int(
                (df[first] & df[second]).sum()
            ),
        })

save_csv(
    pd.DataFrame(pairwise_rows),
    "pairwise_component_overlap_v2.csv"
)

# ---------------------------------------------------------
# 10. SCORE CORRELATION
# ---------------------------------------------------------
correlation = df[
    components
].corr(method="spearman")

save_csv(
    correlation.reset_index().rename(
        columns={"index": "component"}
    ),
    "hybrid_score_correlation_v2.csv"
)

# ---------------------------------------------------------
# 11. TEMPORAL QUALITY SUMMARY
# ---------------------------------------------------------
quality_rows = [
    {
        "measure": "Total jobs",
        "value": len(df),
    },
    {
        "measure": "Jobs with missing spike percentage",
        "value": int(df["spike_rank_missing"].sum()),
    },
    {
        "measure": "Jobs with no measurable variability",
        "value": int(df["no_measurable_variability"].sum()),
    },
    {
        "measure": "Jobs with measurable variability",
        "value": int((~df["no_measurable_variability"]).sum()),
    },
]

quality_summary = pd.DataFrame(quality_rows)

save_csv(
    quality_summary,
    "temporal_quality_summary_v2.csv"
)

# ---------------------------------------------------------
# 12. WEIGHT SENSITIVITY ANALYSIS
# ---------------------------------------------------------
print("\nRunning weight sensitivity analysis...")

weight_scenarios = {
    "equal_weights": (1/3, 1/3, 1/3),
    "workload_power_heavy": (0.4, 0.4, 0.2),
    "temporal_heavy": (0.25, 0.25, 0.50),
}

sensitivity_rows = []

for scenario, weights in weight_scenarios.items():
    w_workload, w_power, w_temporal = weights

    score = (
        w_workload * df["workload_score"]
        + w_power * df["power_score"]
        + w_temporal * df["temporal_score"]
    )

    ranked = score.rank(
        method="average",
        pct=True
    )

    top_mask = ranked >= 1 - TOP_PERCENT

    sensitivity_rows.append({
        "scenario": scenario,
        "workload_weight": w_workload,
        "power_weight": w_power,
        "temporal_weight": w_temporal,
        "top_2pct_jobs": int(top_mask.sum()),
        "spearman_with_equal_hybrid": score.corr(
            df["hybrid_score"],
            method="spearman"
        ),
        "overlap_with_equal_hybrid_top_2pct": int(
            (
                top_mask
                & df["hybrid_top_2pct"]
            ).sum()
        ),
    })

sensitivity = pd.DataFrame(sensitivity_rows)

save_csv(
    sensitivity,
    "hybrid_weight_sensitivity_v2.csv"
)

# ---------------------------------------------------------
# 13. PRINT FINAL RESULTS
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("FULL-POPULATION HYBRID ANOMALY MODEL V2")
print("=" * 60)

print("\nTotal merged jobs:", len(df))

print("\nComponent summary:")
print(component_summary.round(5).to_string(index=False))

print("\nTemporal quality:")
print(quality_summary.to_string(index=False))

print("\nTop 2% overlap:")
print(overlap_summary.round(3).to_string(index=False))

print("\nSpearman correlation:")
print(correlation.round(4))

print("\nWeight sensitivity:")
print(sensitivity.round(4).to_string(index=False))

print("\nTop 10 hybrid candidates:")
display_columns = [
    "job_id",
    "workload_score",
    "power_score",
    "temporal_score",
    "hybrid_score",
    "hybrid_percentile",
    "no_measurable_variability",
]

print(
    df[display_columns]
    .head(10)
    .round(5)
    .to_string(index=False)
)

print("\nAll V2 outputs saved in:")
print(OUTPUT_DIR)

print("\nExecution completed successfully.")