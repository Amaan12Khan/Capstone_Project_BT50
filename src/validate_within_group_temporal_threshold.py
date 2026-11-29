
from pathlib import Path
import numpy as np
import pandas as pd

# =====================================================
# PATHS
# =====================================================
ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "reports" / "allocation_stratified_temporal"
    / "allocation_stratified_all_jobs.csv"
)

OUTPUT_DIR = ROOT / "reports" / "within_group_temporal"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_PERCENT = 0.02


def save(df, filename):
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False)
    print("Saved:", path)


# =====================================================
# 1. LOAD EXISTING RESULTS
# =====================================================
print("\nLoading allocation-stratified results...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

print("Total jobs:", len(df))

required = [
    "job_id",
    "allocation_group",
    "stratified_temporal_score",
    "workload_top_2pct",
    "power_top_2pct",
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")


# =====================================================
# 2. CALCULATE PERCENTILE WITHIN EACH GROUP
# =====================================================
print("\nCalculating within-group percentile ranks...")

df["within_group_temporal_percentile"] = (
    df.groupby("allocation_group", observed=True)
    ["stratified_temporal_score"]
    .rank(method="average", pct=True)
)

# Flag top 2% separately inside each allocation group.
df["within_group_temporal_top_2pct"] = (
    df["within_group_temporal_percentile"]
    >= 1 - TOP_PERCENT
)


# =====================================================
# 3. CREATE GLOBAL STRATIFIED FLAG FOR COMPARISON
# =====================================================
df["global_stratified_top_2pct"] = (
    df["stratified_temporal_score"]
    .rank(method="average", pct=True)
    >= 1 - TOP_PERCENT
)


# =====================================================
# 4. COUNT CANDIDATES BY GROUP
# =====================================================
print("\nCandidate counts by allocation group...")

group_summary = (
    df.groupby("allocation_group", observed=False)
    .agg(
        total_jobs=("job_id", "count"),
        within_group_candidates=(
            "within_group_temporal_top_2pct", "sum"
        ),
        global_candidates=(
            "global_stratified_top_2pct", "sum"
        ),
        workload_candidates=("workload_top_2pct", "sum"),
        power_candidates=("power_top_2pct", "sum"),
    )
    .reset_index()
)

group_summary["within_group_candidate_rate_pct"] = (
    group_summary["within_group_candidates"]
    / group_summary["total_jobs"].replace(0, np.nan)
    * 100
)

save(group_summary, "within_group_candidate_summary.csv")


# =====================================================
# 5. DETECTOR OVERLAP
# =====================================================
print("\nCalculating detector overlap...")

flags = [
    "within_group_temporal_top_2pct",
    "global_stratified_top_2pct",
    "workload_top_2pct",
    "power_top_2pct",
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

save(overlap, "within_group_detector_overlap.csv")


# =====================================================
# 6. DETECTOR AGREEMENT
# =====================================================
df["number_of_detectors_flagging"] = (
    df[
        [
            "within_group_temporal_top_2pct",
            "workload_top_2pct",
            "power_top_2pct",
        ]
    ].sum(axis=1)
)

agreement = (
    df["number_of_detectors_flagging"]
    .value_counts()
    .sort_index()
    .rename_axis("number_of_detectors_flagging")
    .reset_index(name="jobs")
)

agreement["percentage"] = (
    agreement["jobs"] / len(df) * 100
)

save(agreement, "within_group_detector_agreement.csv")


# =====================================================
# 7. TOP CANDIDATES
# =====================================================
print("\nExtracting within-group candidates...")

candidates = df[
    df["within_group_temporal_top_2pct"]
].copy()

candidates = candidates.sort_values(
    ["allocation_group", "within_group_temporal_percentile"],
    ascending=[True, False],
)

save(
    candidates,
    "all_within_group_temporal_candidates.csv"
)

save(
    candidates.head(100),
    "top_100_within_group_temporal_candidates.csv"
)


# =====================================================
# 8. SAVE COMPLETE RESULTS
# =====================================================
save(
    df,
    "within_group_temporal_all_jobs.csv"
)


# =====================================================
# 9. PRINT RESULTS
# =====================================================
print("\n" + "=" * 65)
print("WITHIN-GROUP TEMPORAL THRESHOLD VALIDATION")
print("=" * 65)

print("\nTotal jobs:", len(df))

print(
    "Within-group temporal candidates:",
    int(df["within_group_temporal_top_2pct"].sum())
)

print(
    "Global stratified candidates:",
    int(df["global_stratified_top_2pct"].sum())
)

print("\nAllocation group summary:")
print(group_summary.round(3).to_string(index=False))

print("\nDetector overlap:")
print(overlap.to_string(index=False))

print("\nDetector agreement:")
print(agreement.round(3).to_string(index=False))

print("\nTop 20 within-group candidates:")

display_columns = [
    "job_id",
    "allocation_group",
    "stratified_temporal_score",
    "within_group_temporal_percentile",
    "workload_top_2pct",
    "power_top_2pct",
]

print(
    candidates[display_columns]
    .head(20)
    .round(4)
    .to_string(index=False)
)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nValidation completed successfully.")
