
from pathlib import Path
import numpy as np
import pandas as pd

# =========================================================
# PATHS
# =========================================================
ROOT = Path(__file__).resolve().parents[1]

ENERGY_FILE = ROOT / "reports" / "pm100_energy_anomaly_results.csv"
POWER_FILE = ROOT / "reports" / "pm100_power_anomaly_results.csv"
TEMPORAL_FILE = (
    ROOT / "reports" / "full_temporal_features"
    / "pm100_temporal_features_all.csv"
)

OUTPUT_DIR = ROOT / "reports" / "hybrid_temporal_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_PERCENT = 0.02


def save_csv(data, filename):
    path = OUTPUT_DIR / filename
    data.to_csv(path, index=False)
    print(f"Saved: {path}")


def percentile_rank(series):
    return pd.to_numeric(
        series, errors="coerce"
    ).rank(method="average", pct=True)


def print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# =========================================================
# 1. LOAD FILES
# =========================================================
print_section("LOADING DATA")

for path in [ENERGY_FILE, POWER_FILE, TEMPORAL_FILE]:
    if not path.exists():
        raise FileNotFoundError(path)

energy = pd.read_csv(ENERGY_FILE)
power = pd.read_csv(POWER_FILE)
temporal = pd.read_csv(TEMPORAL_FILE)

print("Energy:", energy.shape)
print("Power:", power.shape)
print("Temporal:", temporal.shape)

for name, data in [
    ("Energy", energy),
    ("Power", power),
    ("Temporal", temporal),
]:
    if "job_id" not in data.columns:
        raise ValueError(f"job_id missing from {name}")

    if data["job_id"].duplicated().any():
        raise ValueError(f"Duplicate job_id in {name}")


# =========================================================
# 2. MERGE SCORES AND TEMPORAL FEATURES
# =========================================================
if "anomaly_score" not in energy.columns:
    raise ValueError("anomaly_score missing from energy results")

if "power_anomaly_score" not in power.columns:
    raise ValueError("power_anomaly_score missing from power results")

energy_part = energy[
    ["job_id", "anomaly_score"]
].rename(
    columns={"anomaly_score": "workload_raw_score"}
)

power_part = power[
    ["job_id", "power_anomaly_score"]
].rename(
    columns={"power_anomaly_score": "power_raw_score"}
)

df = energy_part.merge(power_part, on="job_id", how="inner")
df = df.merge(temporal, on="job_id", how="inner")

print("\nMerged rows:", len(df))

# =========================================================
# 3. CHECK TEMPORAL FEATURES
# =========================================================
print_section("TEMPORAL FEATURE QUALITY")

features = [
    "std_power_w",
    "mad_w",
    "max_to_median_ratio",
    "spike_percentage",
]

for col in features:
    if col not in df.columns:
        raise ValueError(f"Missing temporal feature: {col}")

    df[col] = pd.to_numeric(df[col], errors="coerce")

quality_rows = []

for col in features:
    values = df[col]

    quality_rows.append({
        "feature": col,
        "total_jobs": len(values),
        "valid_values": int(values.notna().sum()),
        "missing_values": int(values.isna().sum()),
        "zero_values": int((values == 0).sum()),
        "positive_values": int((values > 0).sum()),
        "negative_values": int((values < 0).sum()),
        "unique_values": int(values.nunique()),
        "mean": values.mean(),
        "median": values.median(),
        "std": values.std(),
        "p90": values.quantile(0.90),
        "p95": values.quantile(0.95),
        "p99": values.quantile(0.99),
        "maximum": values.max(),
    })

feature_quality = pd.DataFrame(quality_rows)
save_csv(feature_quality, "temporal_feature_quality.csv")

print(feature_quality.round(4).to_string(index=False))


# =========================================================
# 4. CHECK NO-MEASURABLE-VARIABILITY GROUP
# =========================================================
print_section("TEMPORAL VARIABILITY GROUPS")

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

df["temporal_group"] = np.where(
    df["no_measurable_variability"],
    "No measurable variability",
    "Measurable variability"
)

group_rows = []

for group_name, group in df.groupby("temporal_group"):
    row = {
        "group": group_name,
        "jobs": len(group),
        "percentage": len(group) / len(df) * 100,
    }

    for col in features:
        row[f"{col}_median"] = group[col].median()
        row[f"{col}_mean"] = group[col].mean()

    group_rows.append(row)

group_summary = pd.DataFrame(group_rows)
save_csv(group_summary, "temporal_variability_group_summary.csv")

print(group_summary.round(4).to_string(index=False))


# =========================================================
# 5. RECONSTRUCT TEMPORAL SCORE
# =========================================================
print_section("RECONSTRUCTING TEMPORAL SCORE")

rank_columns = []

for col in features:
    rank_col = f"{col}_rank"
    df[rank_col] = percentile_rank(df[col])
    rank_columns.append(rank_col)

# Neutral rank for unavailable spike percentage.
df["spike_rank_missing"] = df["spike_percentage_rank"].isna()
df["spike_percentage_rank"] = (
    df["spike_percentage_rank"].fillna(0.5)
)

df["temporal_score"] = df[rank_columns].mean(axis=1)

# IMPORTANT:
# Convert the average feature-rank score into a percentile
# across the complete population before selecting top 2%.
df["temporal_percentile"] = percentile_rank(
    df["temporal_score"]
)

df["temporal_top_2pct"] = (
    df["temporal_percentile"] >= 1 - TOP_PERCENT
)

print("Temporal score summary:")
print(df["temporal_score"].describe(
    percentiles=[0.50, 0.90, 0.95, 0.98, 0.99]
).round(5))

print("\nTemporal percentile summary:")
print(df["temporal_percentile"].describe().round(5))

print(
    "\nCorrected temporal top 2% jobs:",
    int(df["temporal_top_2pct"].sum())
)


# =========================================================
# 6. TEMPORAL SCORE DISTRIBUTION
# =========================================================
print_section("TEMPORAL SCORE DISTRIBUTION")

df["temporal_score_bin"] = pd.cut(
    df["temporal_score"],
    bins=[
        -np.inf, 0.30, 0.40, 0.50, 0.60,
        0.70, 0.80, 0.90, 1.00, np.inf
    ],
    labels=[
        "<=0.30", "0.30-0.40", "0.40-0.50",
        "0.50-0.60", "0.60-0.70", "0.70-0.80",
        "0.80-0.90", "0.90-1.00", ">1.00"
    ],
    include_lowest=True
)

distribution = (
    df.groupby("temporal_score_bin", observed=False)
    .size()
    .reset_index(name="jobs")
)

distribution["percentage"] = (
    distribution["jobs"] / len(df) * 100
)

save_csv(distribution, "temporal_score_distribution.csv")
print(distribution.to_string(index=False))


# =========================================================
# 7. TOP TEMPORAL CANDIDATES
# =========================================================
print_section("TOP TEMPORAL CANDIDATES")

sort_columns = ["temporal_score"]
if "job_id" in df.columns:
    sort_columns.append("job_id")

df = df.sort_values(
    sort_columns,
    ascending=[False] * len(sort_columns)
).reset_index(drop=True)

display_cols = [
    "job_id",
    "temporal_score",
    "temporal_percentile",
    "std_power_w",
    "mad_w",
    "max_to_median_ratio",
    "spike_percentage",
    "no_measurable_variability",
]

# Add useful metadata if available
for col in [
    "run_time",
    "num_nodes_alloc",
    "node_power_mean",
    "node_power_max",
    "energy_kwh",
]:
    if col in df.columns:
        display_cols.append(col)

top_temporal = df.loc[
    df["temporal_top_2pct"], display_cols
].copy()

save_csv(
    top_temporal.head(100),
    "top_100_temporal_candidates.csv"
)

save_csv(
    top_temporal,
    "all_temporal_top_2pct_candidates.csv"
)

print("\nTop 20 temporal candidates:")
print(top_temporal.head(20).round(4).to_string(index=False))


# =========================================================
# 8. COMPARE COMPONENT TOP 2% GROUPS
# =========================================================
print_section("DETECTOR OVERLAP")

df["workload_score"] = percentile_rank(
    df["workload_raw_score"]
)

df["power_score"] = percentile_rank(
    df["power_raw_score"]
)

df["workload_top_2pct"] = (
    df["workload_score"] >= 1 - TOP_PERCENT
)

df["power_top_2pct"] = (
    df["power_score"] >= 1 - TOP_PERCENT
)

# Use corrected temporal percentile, not raw temporal score.
df["temporal_top_2pct"] = (
    df["temporal_percentile"] >= 1 - TOP_PERCENT
)

component_flags = [
    "workload_top_2pct",
    "power_top_2pct",
    "temporal_top_2pct",
]

overlap_rows = []

for first in component_flags:
    for second in component_flags:
        overlap_rows.append({
            "component_1": first,
            "component_2": second,
            "overlap_jobs": int(
                (df[first] & df[second]).sum()
            ),
        })

overlap = pd.DataFrame(overlap_rows)
save_csv(overlap, "detector_pairwise_overlap.csv")

df["number_of_component_flags"] = (
    df[component_flags].sum(axis=1)
)

agreement = (
    df["number_of_component_flags"]
    .value_counts()
    .sort_index()
    .rename_axis("number_of_detectors_flagging")
    .reset_index(name="jobs")
)

agreement["percentage"] = (
    agreement["jobs"] / len(df) * 100
)

save_csv(agreement, "detector_agreement_summary.csv")

print("\nPairwise overlap:")
print(overlap.to_string(index=False))

print("\nDetector agreement:")
print(agreement.round(3).to_string(index=False))


# =========================================================
# 9. TEMPORAL FEATURE CORRELATION
# =========================================================
print_section("TEMPORAL FEATURE CORRELATION")

correlation = df[
    features + ["temporal_score"]
].corr(method="spearman")

save_csv(
    correlation.reset_index().rename(
        columns={"index": "feature"}
    ),
    "temporal_feature_correlation.csv"
)

print(correlation.round(4).to_string())


# =========================================================
# 10. SAVE COMPLETE VALIDATION DATA
# =========================================================
save_columns = [
    "job_id",
    "temporal_score",
    "temporal_percentile",
    "temporal_top_2pct",
    "no_measurable_variability",
    "spike_rank_missing",
    "workload_score",
    "power_score",
    "workload_top_2pct",
    "power_top_2pct",
    "number_of_component_flags",
] + features

save_columns = [
    col for col in save_columns if col in df.columns
]

save_csv(
    df[save_columns],
    "temporal_validation_all_jobs.csv"
)


# =========================================================
# 11. FINAL REPORT
# =========================================================
print_section("VALIDATION COMPLETED")

print("Total jobs:", len(df))
print(
    "Temporal top 2%:",
    int(df["temporal_top_2pct"].sum())
)
print(
    "Workload top 2%:",
    int(df["workload_top_2pct"].sum())
)
print(
    "Power top 2%:",
    int(df["power_top_2pct"].sum())
)
print(
    "Jobs with missing spike percentage:",
    int(df["spike_rank_missing"].sum())
)
print(
    "Jobs with no measurable variability:",
    int(df["no_measurable_variability"].sum())
)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nValidation completed successfully.")
