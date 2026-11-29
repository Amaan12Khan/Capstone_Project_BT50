
from pathlib import Path
import numpy as np
import pandas as pd

# =========================================================
# PATHS
# =========================================================
ROOT = Path(__file__).resolve().parents[1]

ENERGY_FILE = (
    ROOT / "reports" / "pm100_energy_anomaly_results.csv"
)

POWER_FILE = (
    ROOT / "reports" / "pm100_power_anomaly_results.csv"
)

WITHIN_GROUP_FILE = (
    ROOT / "reports" / "within_group_temporal"
    / "within_group_temporal_all_jobs.csv"
)

V2_FILE = (
    ROOT / "reports" / "hybrid_anomaly_v2"
    / "hybrid_anomaly_results_v2.csv"
)

OUTPUT_DIR = ROOT / "reports" / "hybrid_anomaly_v3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_PERCENT = 0.02


# =========================================================
# HELPER FUNCTIONS
# =========================================================
def save_csv(data, filename):
    path = OUTPUT_DIR / filename
    data.to_csv(path, index=False)
    print("Saved:", path)


def percentile_rank(series):
    return pd.to_numeric(
        series, errors="coerce"
    ).rank(method="average", pct=True)


def require_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")


# =========================================================
# 1. LOAD DATA
# =========================================================
print("\nLoading anomaly detection results...")

for path in [
    ENERGY_FILE,
    POWER_FILE,
    WITHIN_GROUP_FILE,
    V2_FILE,
]:
    require_file(path)

energy = pd.read_csv(ENERGY_FILE)
power = pd.read_csv(POWER_FILE)
temporal = pd.read_csv(WITHIN_GROUP_FILE)
v2 = pd.read_csv(V2_FILE)

print("Energy:", energy.shape)
print("Power:", power.shape)
print("Within-group temporal:", temporal.shape)
print("V2:", v2.shape)


# =========================================================
# 2. VALIDATE INPUTS
# =========================================================
for name, data in [
    ("Energy", energy),
    ("Power", power),
    ("Temporal", temporal),
    ("V2", v2),
]:
    if "job_id" not in data.columns:
        raise ValueError(f"job_id missing from {name}")

    if data["job_id"].duplicated().any():
        raise ValueError(f"Duplicate job IDs in {name}")


required_temporal = [
    "within_group_temporal_percentile",
    "within_group_temporal_top_2pct",
    "allocation_group",
]

missing = [
    col for col in required_temporal
    if col not in temporal.columns
]

if missing:
    raise ValueError(
        f"Missing within-group temporal columns: {missing}"
    )

if "anomaly_score" not in energy.columns:
    raise ValueError("anomaly_score missing from energy file")

if "power_anomaly_score" not in power.columns:
    raise ValueError("power_anomaly_score missing from power file")

if "hybrid_score" not in v2.columns:
    raise ValueError("hybrid_score missing from V2 file")


# =========================================================
# 3. PREPARE COMPONENT DATA
# =========================================================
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

temporal_part = temporal[
    [
        "job_id",
        "allocation_group",
        "within_group_temporal_percentile",
        "within_group_temporal_top_2pct",
        "stratified_temporal_score",
        "workload_top_2pct",
        "power_top_2pct",
    ]
].copy()

v2_part = v2[
    ["job_id", "hybrid_score", "hybrid_percentile"]
].rename(
    columns={
        "hybrid_score": "v2_hybrid_score",
        "hybrid_percentile": "v2_hybrid_percentile",
    }
)


# =========================================================
# 4. MERGE DATASETS
# =========================================================
print("\nMerging component data...")

df = energy_part.merge(
    power_part,
    on="job_id",
    how="inner",
    validate="one_to_one",
)

df = df.merge(
    temporal_part,
    on="job_id",
    how="inner",
    validate="one_to_one",
)

df = df.merge(
    v2_part,
    on="job_id",
    how="inner",
    validate="one_to_one",
)

print("Merged dataset:", df.shape)

if len(df) != len(energy):
    print(
        "Warning: merged job count differs from energy dataset."
    )

if df[
    [
        "workload_raw_score",
        "power_raw_score",
        "within_group_temporal_percentile",
    ]
].isna().any().any():
    raise ValueError(
        "Missing component scores detected. "
        "Investigate before calculating hybrid scores."
    )


# =========================================================
# 5. NORMALIZE ALL COMPONENTS
# =========================================================
print("\nNormalizing component scores...")

df["workload_score"] = percentile_rank(
    df["workload_raw_score"]
)

df["power_score"] = percentile_rank(
    df["power_raw_score"]
)

# This percentile is already calculated within each
# resource-allocation group.
df["temporal_score"] = pd.to_numeric(
    df["within_group_temporal_percentile"],
    errors="coerce",
)

if df["temporal_score"].isna().any():
    raise ValueError(
        "Missing within-group temporal percentile."
    )

# Ensure all scores are within valid percentile bounds.
for col in [
    "workload_score",
    "power_score",
    "temporal_score",
]:
    if not df[col].between(0, 1).all():
        raise ValueError(f"Invalid percentile values in {col}")


# =========================================================
# 6. CALCULATE V3 HYBRID SCORE
# =========================================================
print("\nCalculating V3 hybrid score...")

# Equal weighting across the complete population.
df["hybrid_v3_score"] = (
    df["workload_score"]
    + df["power_score"]
    + df["temporal_score"]
) / 3

df["hybrid_v3_percentile"] = percentile_rank(
    df["hybrid_v3_score"]
)

df["hybrid_v3_top_2pct"] = (
    df["hybrid_v3_percentile"] >= 1 - TOP_PERCENT
)


# =========================================================
# 7. COMPONENT TOP 2% FLAGS
# =========================================================
df["workload_top_2pct_v3"] = (
    df["workload_score"] >= 1 - TOP_PERCENT
)

df["power_top_2pct_v3"] = (
    df["power_score"] >= 1 - TOP_PERCENT
)

df["temporal_top_2pct_v3"] = (
    df["temporal_score"] >= 1 - TOP_PERCENT
)

df["number_of_component_flags"] = (
    df[
        [
            "workload_top_2pct_v3",
            "power_top_2pct_v3",
            "temporal_top_2pct_v3",
        ]
    ].sum(axis=1)
)


# =========================================================
# 8. COMPARE V2 AND V3
# =========================================================
print("\nComparing V2 and V3...")

df["v2_top_2pct"] = (
    df["v2_hybrid_percentile"] >= 1 - TOP_PERCENT
)

df["v3_top_2pct"] = df["hybrid_v3_top_2pct"]

comparison = pd.DataFrame([
    {
        "model": "Hybrid V2",
        "top_2pct_jobs": int(df["v2_top_2pct"].sum()),
    },
    {
        "model": "Hybrid V3",
        "top_2pct_jobs": int(df["v3_top_2pct"].sum()),
    },
])

comparison["percentage_of_population"] = (
    comparison["top_2pct_jobs"] / len(df) * 100
)

save_csv(
    comparison,
    "v2_v3_candidate_count_comparison.csv",
)

v2_v3_overlap = int(
    (df["v2_top_2pct"] & df["v3_top_2pct"]).sum()
)

v2_v3_union = int(
    (df["v2_top_2pct"] | df["v3_top_2pct"]).sum()
)

jaccard = (
    v2_v3_overlap / v2_v3_union
    if v2_v3_union else np.nan
)

v2_v3_correlation = df[
    ["v2_hybrid_score", "hybrid_v3_score"]
].corr(method="spearman")

save_csv(
    v2_v3_correlation.reset_index().rename(
        columns={"index": "model"}
    ),
    "v2_v3_score_correlation.csv",
)


# =========================================================
# 9. DETECTOR OVERLAP
# =========================================================
print("\nCalculating detector overlap...")

flags = [
    "workload_top_2pct_v3",
    "power_top_2pct_v3",
    "temporal_top_2pct_v3",
    "hybrid_v3_top_2pct",
]

overlap_rows = []

for first in flags:
    for second in flags:
        overlap_rows.append({
            "component_1": first,
            "component_2": second,
            "overlap_count": int(
                (df[first] & df[second]).sum()
            ),
        })

overlap = pd.DataFrame(overlap_rows)

save_csv(
    overlap,
    "v3_component_overlap.csv",
)


# =========================================================
# 10. COMPONENT AGREEMENT
# =========================================================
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

save_csv(
    agreement,
    "v3_detector_agreement.csv",
)


# =========================================================
# 11. COMPONENT SUMMARY
# =========================================================
summary_rows = []

components = [
    "workload_score",
    "power_score",
    "temporal_score",
    "hybrid_v3_score",
]

for col in components:
    values = df[col]

    summary_rows.append({
        "component": col,
        "count": int(values.count()),
        "mean": values.mean(),
        "median": values.median(),
        "std": values.std(),
        "minimum": values.min(),
        "maximum": values.max(),
    })

component_summary = pd.DataFrame(summary_rows)

save_csv(
    component_summary,
    "v3_component_summary.csv",
)


# =========================================================
# 12. WEIGHT SENSITIVITY ANALYSIS
# =========================================================
print("\nRunning weight sensitivity analysis...")

scenarios = {
    "equal_weights": (1/3, 1/3, 1/3),
    "workload_power_heavy": (0.4, 0.4, 0.2),
    "temporal_heavy": (0.25, 0.25, 0.50),
    "workload_heavy": (0.50, 0.25, 0.25),
    "power_heavy": (0.25, 0.50, 0.25),
}

sensitivity_rows = []

for name, weights in scenarios.items():
    w, p, t = weights

    score = (
        w * df["workload_score"]
        + p * df["power_score"]
        + t * df["temporal_score"]
    )

    score_percentile = percentile_rank(score)

    top_mask = score_percentile >= 1 - TOP_PERCENT

    sensitivity_rows.append({
        "scenario": name,
        "workload_weight": w,
        "power_weight": p,
        "temporal_weight": t,
        "top_2pct_jobs": int(top_mask.sum()),
        "spearman_with_equal_v3": score.corr(
            df["hybrid_v3_score"],
            method="spearman",
        ),
        "overlap_with_equal_v3_top_2pct": int(
            (top_mask & df["v3_top_2pct"]).sum()
        ),
    })

sensitivity = pd.DataFrame(sensitivity_rows)

save_csv(
    sensitivity,
    "v3_weight_sensitivity.csv",
)


# =========================================================
# 13. TOP 100 V3 CANDIDATES
# =========================================================
df = df.sort_values(
    "hybrid_v3_score",
    ascending=False,
).reset_index(drop=True)

top_100 = df.head(100).copy()

save_csv(
    top_100,
    "top_100_hybrid_anomalies_v3.csv",
)

save_csv(
    df,
    "hybrid_anomaly_results_v3.csv",
)


# =========================================================
# 14. SAVE V3 TOP 2% ONLY
# =========================================================
v3_candidates = df[
    df["hybrid_v3_top_2pct"]
].copy()

save_csv(
    v3_candidates,
    "hybrid_v3_top_2pct_candidates.csv",
)


# =========================================================
# 15. FINAL REPORT
# =========================================================
print("\n" + "=" * 65)
print("HYBRID ANOMALY MODEL V3")
print("=" * 65)

print("\nTotal jobs:", len(df))

print("\nComponent summary:")
print(component_summary.round(5).to_string(index=False))

print("\nV2 vs V3 candidate comparison:")
print(comparison.round(4).to_string(index=False))

print("\nV2/V3 top 2% overlap:", v2_v3_overlap)
print("V2/V3 top 2% union:", v2_v3_union)
print("V2/V3 Jaccard similarity:", round(jaccard, 5))

print("\nV2/V3 Spearman correlation:")
print(v2_v3_correlation.round(4))

print("\nDetector overlap:")
print(overlap.to_string(index=False))

print("\nDetector agreement:")
print(agreement.round(3).to_string(index=False))

print("\nWeight sensitivity:")
print(sensitivity.round(4).to_string(index=False))

print("\nTop 10 V3 candidates:")

display_columns = [
    "job_id",
    "allocation_group",
    "workload_score",
    "power_score",
    "temporal_score",
    "hybrid_v3_score",
    "hybrid_v3_percentile",
    "number_of_component_flags",
]

display_columns = [
    c for c in display_columns if c in df.columns
]

print(
    df[display_columns]
    .head(10)
    .round(5)
    .to_string(index=False)
)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nHybrid anomaly model V3 completed successfully.")
