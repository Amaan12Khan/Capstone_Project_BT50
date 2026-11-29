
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

OUTPUT_DIR = ROOT / "reports" / "scale_adjusted_temporal"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_PERCENT = 0.02


def save_csv(df, filename):
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False)
    print(f"Saved: {path}")


def rank(series):
    return pd.to_numeric(
        series, errors="coerce"
    ).rank(method="average", pct=True)


def make_temporal_score(df, std_col, mad_col):
    feature_columns = [
        std_col,
        mad_col,
        "max_to_median_ratio",
        "spike_percentage",
    ]

    rank_columns = []

    for col in feature_columns:
        rank_col = col + "_rank"
        df[rank_col] = rank(df[col])
        rank_columns.append(rank_col)

    # Keep the same four-feature scoring formula.
    # Missing spike percentages receive neutral rank.
    df["spike_percentage_rank"] = (
        df["spike_percentage_rank"].fillna(0.5)
    )

    return df[rank_columns].mean(axis=1)


def main():
    print("\nLoading datasets...")

    energy = pd.read_csv(ENERGY_FILE)
    power = pd.read_csv(POWER_FILE)
    temporal = pd.read_csv(TEMPORAL_FILE)

    for name, data in [
        ("energy", energy),
        ("power", power),
        ("temporal", temporal),
    ]:
        if "job_id" not in data.columns:
            raise ValueError(f"job_id missing from {name}")

        if data["job_id"].duplicated().any():
            raise ValueError(f"Duplicate job_id in {name}")

    required = [
        "num_nodes_alloc",
        "std_power_w",
        "mad_w",
        "max_to_median_ratio",
        "spike_percentage",
    ]

    missing = [c for c in required if c not in temporal.columns]

    if missing:
        raise ValueError(
            f"Missing columns in temporal file: {missing}"
        )

    df = energy[["job_id", "anomaly_score"]].rename(
        columns={"anomaly_score": "workload_raw_score"}
    )

    power_part = power[
        ["job_id", "power_anomaly_score"]
    ].rename(
        columns={"power_anomaly_score": "power_raw_score"}
    )

    df = df.merge(power_part, on="job_id", how="inner")
    df = df.merge(temporal, on="job_id", how="inner")

    print("Merged jobs:", len(df))

    # -----------------------------------------------------
    # 1. CONVERT FEATURES
    # -----------------------------------------------------
    numeric_columns = [
        "num_nodes_alloc",
        "std_power_w",
        "mad_w",
        "max_to_median_ratio",
        "spike_percentage",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if (df["num_nodes_alloc"] <= 0).any():
        raise ValueError(
            "Invalid node allocations found. "
            "Inspect these rows before continuing."
        )

    if df[numeric_columns].isna().any().any():
        print(
            "Warning: missing numeric values detected. "
            "The script will preserve missing values where possible."
        )

    # -----------------------------------------------------
    # 2. ORIGINAL TEMPORAL FEATURES
    # -----------------------------------------------------
    df["original_std_w"] = df["std_power_w"]
    df["original_mad_w"] = df["mad_w"]

    # -----------------------------------------------------
    # 3. PER-NODE NORMALIZATION
    # -----------------------------------------------------
    df["std_power_per_node_w"] = (
        df["std_power_w"] / df["num_nodes_alloc"]
    )

    df["mad_per_node_w"] = (
        df["mad_w"] / df["num_nodes_alloc"]
    )

    # -----------------------------------------------------
    # 4. OLD TEMPORAL SCORE
    # -----------------------------------------------------
    print("\nCalculating original temporal score...")

    df["original_temporal_score"] = make_temporal_score(
        df,
        "original_std_w",
        "original_mad_w",
    )

    df["original_temporal_percentile"] = rank(
        df["original_temporal_score"]
    )

    df["original_temporal_top_2pct"] = (
        df["original_temporal_percentile"]
        >= 1 - TOP_PERCENT
    )

    # -----------------------------------------------------
    # 5. SCALE-ADJUSTED TEMPORAL SCORE
    # -----------------------------------------------------
    print("Calculating scale-adjusted temporal score...")

    df["adjusted_temporal_score"] = make_temporal_score(
        df,
        "std_power_per_node_w",
        "mad_per_node_w",
    )

    df["adjusted_temporal_percentile"] = rank(
        df["adjusted_temporal_score"]
    )

    df["adjusted_temporal_top_2pct"] = (
        df["adjusted_temporal_percentile"]
        >= 1 - TOP_PERCENT
    )

    # -----------------------------------------------------
    # 6. WORKLOAD AND POWER TOP 2%
    # -----------------------------------------------------
    df["workload_score"] = rank(df["workload_raw_score"])
    df["power_score"] = rank(df["power_raw_score"])

    df["workload_top_2pct"] = (
        df["workload_score"] >= 1 - TOP_PERCENT
    )

    df["power_top_2pct"] = (
        df["power_score"] >= 1 - TOP_PERCENT
    )

    # -----------------------------------------------------
    # 7. TOP 2% OVERLAP
    # -----------------------------------------------------
    print("\nComparing original and adjusted candidates...")

    flag_columns = [
        "original_temporal_top_2pct",
        "adjusted_temporal_top_2pct",
        "workload_top_2pct",
        "power_top_2pct",
    ]

    overlap_rows = []

    for first in flag_columns:
        for second in flag_columns:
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
        "temporal_candidate_overlap.csv"
    )

    # -----------------------------------------------------
    # 8. RANKING STABILITY
    # -----------------------------------------------------
    ranking_correlation = df[
        [
            "original_temporal_score",
            "adjusted_temporal_score",
            "num_nodes_alloc",
        ]
    ].corr(method="spearman")

    save_csv(
        ranking_correlation.reset_index().rename(
            columns={"index": "feature"}
        ),
        "temporal_ranking_correlation.csv"
    )

    # -----------------------------------------------------
    # 9. FEATURE DISTRIBUTIONS
    # -----------------------------------------------------
    distribution_columns = [
        "original_std_w",
        "original_mad_w",
        "std_power_per_node_w",
        "mad_per_node_w",
        "max_to_median_ratio",
        "spike_percentage",
    ]

    distribution_rows = []

    for col in distribution_columns:
        values = df[col]

        distribution_rows.append({
            "feature": col,
            "valid_count": int(values.notna().sum()),
            "missing_count": int(values.isna().sum()),
            "mean": values.mean(),
            "median": values.median(),
            "std": values.std(),
            "p90": values.quantile(0.90),
            "p95": values.quantile(0.95),
            "p99": values.quantile(0.99),
            "maximum": values.max(),
        })

    distribution = pd.DataFrame(distribution_rows)

    save_csv(
        distribution,
        "scale_adjusted_feature_distribution.csv"
    )

    # -----------------------------------------------------
    # 10. NODE ALLOCATION GROUP ANALYSIS
    # -----------------------------------------------------
    df["node_group"] = pd.cut(
        df["num_nodes_alloc"],
        bins=[0, 1, 8, 16, 32, 64, 128, 256, np.inf],
        labels=[
            "1 node",
            "2-8 nodes",
            "9-16 nodes",
            "17-32 nodes",
            "33-64 nodes",
            "65-128 nodes",
            "129-256 nodes",
            "Above 256 nodes",
        ],
        include_lowest=True,
    )

    group_summary = (
        df.groupby("node_group", observed=False)
        .agg(
            jobs=("job_id", "count"),
            median_std=("original_std_w", "median"),
            median_std_per_node=(
                "std_power_per_node_w", "median"
            ),
            median_mad=("original_mad_w", "median"),
            median_mad_per_node=(
                "mad_per_node_w", "median"
            ),
            original_flagged=(
                "original_temporal_top_2pct", "sum"
            ),
            adjusted_flagged=(
                "adjusted_temporal_top_2pct", "sum"
            ),
        )
        .reset_index()
    )

    save_csv(
        group_summary,
        "temporal_node_allocation_comparison.csv"
    )

    # -----------------------------------------------------
    # 11. TOP 100 OLD AND NEW CANDIDATES
    # -----------------------------------------------------
    metadata = [
        "job_id",
        "num_nodes_alloc",
        "run_time",
        "original_std_w",
        "std_power_per_node_w",
        "original_mad_w",
        "mad_per_node_w",
        "max_to_median_ratio",
        "spike_percentage",
        "original_temporal_score",
        "adjusted_temporal_score",
        "original_temporal_percentile",
        "adjusted_temporal_percentile",
        "workload_top_2pct",
        "power_top_2pct",
    ]

    metadata = [c for c in metadata if c in df.columns]

    old_top = df.sort_values(
        "original_temporal_score",
        ascending=False
    ).head(100)

    new_top = df.sort_values(
        "adjusted_temporal_score",
        ascending=False
    ).head(100)

    save_csv(
        old_top[metadata],
        "top_100_original_temporal_candidates.csv"
    )

    save_csv(
        new_top[metadata],
        "top_100_adjusted_temporal_candidates.csv"
    )

    # -----------------------------------------------------
    # 12. FULL RESULTS
    # -----------------------------------------------------
    save_csv(
        df,
        "scale_adjusted_temporal_all_jobs.csv"
    )

    # -----------------------------------------------------
    # 13. FINAL SUMMARY
    # -----------------------------------------------------
    print("\n" + "=" * 65)
    print("SCALE-ADJUSTED TEMPORAL VALIDATION")
    print("=" * 65)

    print("Total jobs:", len(df))

    print(
        "Original temporal top 2%:",
        int(df["original_temporal_top_2pct"].sum())
    )

    print(
        "Adjusted temporal top 2%:",
        int(df["adjusted_temporal_top_2pct"].sum())
    )

    print("\nRanking correlation:")
    print(ranking_correlation.round(4))

    print("\nCandidate overlap:")
    print(overlap.to_string(index=False))

    print("\nNode allocation comparison:")
    print(group_summary.round(4).to_string(index=False))

    print("\nTop 10 adjusted temporal candidates:")
    print(
        new_top[metadata]
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\nOutputs saved to:")
    print(OUTPUT_DIR)

    print("\nValidation completed successfully.")


if __name__ == "__main__":
    main()
