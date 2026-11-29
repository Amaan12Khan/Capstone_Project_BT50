
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ENERGY_FILE = ROOT / "reports" / "pm100_energy_anomaly_results.csv"
POWER_FILE = ROOT / "reports" / "pm100_power_anomaly_results.csv"
TEMPORAL_FILE = (
    ROOT / "reports" / "full_temporal_features"
    / "pm100_temporal_features_all.csv"
)
SCALE_FILE = (
    ROOT / "reports" / "scale_adjusted_temporal"
    / "scale_adjusted_temporal_all_jobs.csv"
)

OUT = ROOT / "reports" / "allocation_stratified_temporal"
OUT.mkdir(parents=True, exist_ok=True)

TOP_PERCENT = 0.02


def save(df, name):
    path = OUT / name
    df.to_csv(path, index=False)
    print("Saved:", path)


def rank(s):
    return pd.to_numeric(
        s, errors="coerce"
    ).rank(method="average", pct=True)


def main():
    print("Loading data...")

    energy = pd.read_csv(ENERGY_FILE)
    power = pd.read_csv(POWER_FILE)
    temporal = pd.read_csv(TEMPORAL_FILE)
    scale = pd.read_csv(SCALE_FILE)

    for name, data in [
        ("energy", energy),
        ("power", power),
        ("temporal", temporal),
        ("scale", scale),
    ]:
        if data["job_id"].duplicated().any():
            raise ValueError(f"Duplicate job IDs in {name}")

    df = energy[["job_id", "anomaly_score"]].rename(
        columns={"anomaly_score": "workload_raw_score"}
    )

    p = power[["job_id", "power_anomaly_score"]].rename(
        columns={"power_anomaly_score": "power_raw_score"}
    )

    s = scale[
        [
            "job_id",
            "original_temporal_score",
            "adjusted_temporal_score",
        ]
    ]

    df = df.merge(p, on="job_id", how="inner")
    df = df.merge(temporal, on="job_id", how="inner")
    df = df.merge(s, on="job_id", how="inner")

    print("Merged jobs:", len(df))

    df["num_nodes_alloc"] = pd.to_numeric(
        df["num_nodes_alloc"], errors="coerce"
    )

    # --------------------------------------------------
    # 1. DEFINE RESOURCE ALLOCATION STRATA
    # --------------------------------------------------
    bins = [0, 1, 8, 16, 32, 64, 128, 256, np.inf]

    labels = [
        "1 node",
        "2-8 nodes",
        "9-16 nodes",
        "17-32 nodes",
        "33-64 nodes",
        "65-128 nodes",
        "129-256 nodes",
        "Above 256 nodes",
    ]

    df["allocation_group"] = pd.cut(
        df["num_nodes_alloc"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    if df["allocation_group"].isna().any():
        raise ValueError(
            "Some jobs have invalid or missing allocation groups."
        )

    # --------------------------------------------------
    # 2. REBUILD TEMPORAL FEATURE RANKS
    # --------------------------------------------------
    features = [
        "std_power_w",
        "mad_w",
        "max_to_median_ratio",
        "spike_percentage",
    ]

    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")

        global_rank = rank(df[col])

        # Rank within allocation group.
        group_rank = df.groupby(
            "allocation_group",
            observed=True
        )[col].rank(method="average", pct=True)

        df[f"{col}_global_rank"] = global_rank
        df[f"{col}_group_rank"] = group_rank

    # Missing spike percentage receives neutral rank.
    df["spike_percentage_global_rank"] = (
        df["spike_percentage_global_rank"].fillna(0.5)
    )

    df["spike_percentage_group_rank"] = (
        df["spike_percentage_group_rank"].fillna(0.5)
    )

    global_rank_cols = [
        f"{c}_global_rank" for c in features
    ]

    group_rank_cols = [
        f"{c}_group_rank" for c in features
    ]

    df["global_temporal_score"] = df[
        global_rank_cols
    ].mean(axis=1)

    df["stratified_temporal_score"] = df[
        group_rank_cols
    ].mean(axis=1)

    # Global percentile of the stratified score.
    df["stratified_temporal_percentile"] = rank(
        df["stratified_temporal_score"]
    )

    df["global_temporal_percentile"] = rank(
        df["global_temporal_score"]
    )

    # --------------------------------------------------
    # 3. SELECT TOP 2%
    # --------------------------------------------------
    df["global_temporal_top_2pct"] = (
        df["global_temporal_percentile"] >= 1 - TOP_PERCENT
    )

    df["adjusted_temporal_top_2pct"] = (
        df["adjusted_temporal_score"].rank(
            method="average", pct=True
        ) >= 1 - TOP_PERCENT
    )

    df["stratified_temporal_top_2pct"] = (
        df["stratified_temporal_percentile"]
        >= 1 - TOP_PERCENT
    )

    # --------------------------------------------------
    # 4. WORKLOAD AND POWER TOP 2%
    # --------------------------------------------------
    df["workload_score"] = rank(df["workload_raw_score"])
    df["power_score"] = rank(df["power_raw_score"])

    df["workload_top_2pct"] = (
        df["workload_score"] >= 1 - TOP_PERCENT
    )

    df["power_top_2pct"] = (
        df["power_score"] >= 1 - TOP_PERCENT
    )

    # --------------------------------------------------
    # 5. RANKING CORRELATIONS
    # --------------------------------------------------
    score_columns = [
        "global_temporal_score",
        "adjusted_temporal_score",
        "stratified_temporal_score",
    ]

    corr = df[score_columns].corr(method="spearman")

    save(
        corr.reset_index().rename(
            columns={"index": "score"}
        ),
        "temporal_score_correlations.csv"
    )

    # --------------------------------------------------
    # 6. TOP 2% OVERLAP
    # --------------------------------------------------
    flags = [
        "global_temporal_top_2pct",
        "adjusted_temporal_top_2pct",
        "stratified_temporal_top_2pct",
        "workload_top_2pct",
        "power_top_2pct",
    ]

    overlap_rows = []

    for first in flags:
        for second in flags:
            overlap_rows.append({
                "component_1": first,
                "component_2": second,
                "overlap": int(
                    (df[first] & df[second]).sum()
                ),
            })

    overlap = pd.DataFrame(overlap_rows)
    save(overlap, "temporal_candidate_overlap.csv")

    # --------------------------------------------------
    # 7. CANDIDATE COUNTS BY ALLOCATION GROUP
    # --------------------------------------------------
    group_rows = []

    for group_name, group in df.groupby(
        "allocation_group",
        observed=False
    ):
        row = {
            "allocation_group": str(group_name),
            "jobs": len(group),
        }

        for flag in [
            "global_temporal_top_2pct",
            "adjusted_temporal_top_2pct",
            "stratified_temporal_top_2pct",
        ]:
            row[flag + "_count"] = int(group[flag].sum())

            row[flag + "_rate_pct"] = (
                group[flag].mean() * 100
                if len(group) else np.nan
            )

        group_rows.append(row)

    group_summary = pd.DataFrame(group_rows)

    save(
        group_summary,
        "allocation_group_candidate_comparison.csv"
    )

    # --------------------------------------------------
    # 8. STRATIFIED TOP CANDIDATES
    # --------------------------------------------------
    top = df.sort_values(
        "stratified_temporal_score",
        ascending=False
    ).head(100)

    top_columns = [
        "job_id",
        "allocation_group",
        "num_nodes_alloc",
        "run_time",
        "std_power_w",
        "mad_w",
        "max_to_median_ratio",
        "spike_percentage",
        "global_temporal_score",
        "adjusted_temporal_score",
        "stratified_temporal_score",
        "workload_top_2pct",
        "power_top_2pct",
    ]

    top_columns = [
        c for c in top_columns if c in top.columns
    ]

    save(
        top[top_columns],
        "top_100_stratified_temporal_candidates.csv"
    )

    # --------------------------------------------------
    # 9. SAVE FULL RESULTS
    # --------------------------------------------------
    save(df, "allocation_stratified_all_jobs.csv")

    # --------------------------------------------------
    # 10. PRINT RESULTS
    # --------------------------------------------------
    print("\n" + "=" * 65)
    print("ALLOCATION-STRATIFIED TEMPORAL VALIDATION")
    print("=" * 65)

    print("Total jobs:", len(df))

    print("\nTop 2% candidate counts:")

    for flag in [
        "global_temporal_top_2pct",
        "adjusted_temporal_top_2pct",
        "stratified_temporal_top_2pct",
        "workload_top_2pct",
        "power_top_2pct",
    ]:
        print(flag, int(df[flag].sum()))

    print("\nRanking correlations:")
    print(corr.round(4))

    print("\nCandidate overlap:")
    print(overlap.to_string(index=False))

    print("\nAllocation group comparison:")
    print(group_summary.round(3).to_string(index=False))

    print("\nTop 20 stratified candidates:")
    print(top[top_columns].head(20).round(4).to_string(index=False))

    print("\nOutputs:", OUT)
    print("Validation completed successfully.")


if __name__ == "__main__":
    main()
