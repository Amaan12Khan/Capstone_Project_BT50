
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "m100_sample" / "rack_0"
OUTPUT_DIR = ROOT / "reports" / "m100_rolling_window_optimization_v1"

POWER_COL = "total_power_avg"

# Common cutoff used in the previous M100 baseline experiment
TEST_CUTOFF = pd.Timestamp("2022-04-01 11:30:00", tz="UTC")

CADENCE = pd.Timedelta(minutes=15)
GAP_TOLERANCE = pd.Timedelta(minutes=1)

HORIZONS = {
    "15min": 1,
    "30min": 2,
    "60min": 4,
}

ROLLING_WINDOWS = [2, 4, 8, 16, 32]


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def find_timestamp_column(columns):
    candidates = [
        "timestamp",
        "Timestamp",
        "time",
        "Time",
        "datetime",
        "Datetime",
        "date",
        "Date",
    ]

    for candidate in candidates:
        if candidate in columns:
            return candidate

    return None


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "samples": len(y_true),
    }


def load_node_file(path):
    # Read the schema first to avoid loading unnecessary sensor columns.
    try:
        import pyarrow.parquet as pq

        schema_columns = pq.read_schema(path).names
        timestamp_col = find_timestamp_column(schema_columns)

        if timestamp_col is not None and POWER_COL in schema_columns:
            df = pd.read_parquet(
                path,
                columns=[timestamp_col, POWER_COL],
            )
        else:
            df = pd.read_parquet(path)

    except Exception:
        df = pd.read_parquet(path)

    timestamp_col = find_timestamp_column(df.columns)

    if timestamp_col is not None:
        timestamps = pd.to_datetime(
            df[timestamp_col], errors="coerce", utc=True
        )
    elif isinstance(df.index, pd.DatetimeIndex):
        timestamps = pd.to_datetime(df.index, errors="coerce", utc=True)
    else:
        raise ValueError(
            f"Could not identify timestamp column in {path.name}. "
            f"Available columns: {list(df.columns)[:20]}"
        )

    if POWER_COL not in df.columns:
        raise ValueError(
            f"{POWER_COL} not found in {path.name}. "
            f"Available columns: {list(df.columns)[:20]}"
        )

    result = pd.DataFrame({
        "timestamp": timestamps,
        "power": pd.to_numeric(df[POWER_COL], errors="coerce"),
    })

    result = result.dropna(subset=["timestamp", "power"])
    result = result.sort_values("timestamp")
    result = result.drop_duplicates(subset=["timestamp"], keep="first")
    result = result.reset_index(drop=True)

    return result


def prepare_segments(df):
    """
    Split at missing-time gaps. No rolling average or forecast
    target is allowed to cross a gap.
    """
    time_diff = df["timestamp"].diff()

    new_segment = (
        time_diff.isna()
        | (time_diff <= pd.Timedelta(0))
        | (time_diff > CADENCE + GAP_TOLERANCE)
    )

    df = df.copy()
    df["segment_id"] = new_segment.cumsum()

    return df


def build_node_predictions(path):
    node_id = path.stem
    df = load_node_file(path)
    df = prepare_segments(df)

    node_results = []

    for segment_id, segment in df.groupby("segment_id", sort=False):
        segment = segment.copy().reset_index(drop=True)

        if len(segment) < max(ROLLING_WINDOWS) + max(HORIZONS.values()):
            continue

        # Rolling means include the current reading and past readings only.
        for window in ROLLING_WINDOWS:
            segment[f"rolling_{window}"] = (
                segment["power"]
                .rolling(window=window, min_periods=window)
                .mean()
            )

        # Forecast targets and their actual timestamps.
        for horizon_name, steps in HORIZONS.items():
            segment[f"target_{horizon_name}"] = segment["power"].shift(-steps)
            segment[f"target_time_{horizon_name}"] = (
                segment["timestamp"].shift(-steps)
            )

        # Require the full 32-reading history and all three future targets.
        # This creates a common row set for every method and horizon.
        required_columns = (
            ["power", "rolling_32"]
            + [f"rolling_{w}" for w in ROLLING_WINDOWS]
            + [f"target_{h}" for h in HORIZONS]
            + [f"target_time_{h}" for h in HORIZONS]
        )

        segment = segment.dropna(subset=required_columns).copy()

        if segment.empty:
            continue

        for horizon_name in HORIZONS:
            target_time_col = f"target_time_{horizon_name}"
            target_col = f"target_{horizon_name}"

            # Test split is based on the time of the forecast target.
            test = segment[
                segment[target_time_col] >= TEST_CUTOFF
            ].copy()

            if test.empty:
                continue

            common = pd.DataFrame({
                "node_id": node_id,
                "segment_id": segment_id,
                "timestamp": test["timestamp"].values,
                "target_timestamp": test[target_time_col].values,
                "horizon": horizon_name,
                "actual": test[target_col].values,
                "Persistence": test["power"].values,
            })

            for window in ROLLING_WINDOWS:
                common[f"Rolling_Mean_{window}"] = (
                    test[f"rolling_{window}"].values
                )

            node_results.append(common)

    if not node_results:
        return pd.DataFrame()

    return pd.concat(node_results, ignore_index=True)


# ---------------------------------------------------------
# Main experiment
# ---------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(DATA_DIR.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {DATA_DIR}"
        )

    print("=" * 65)
    print("M100 ROLLING-WINDOW OPTIMIZATION V1")
    print("=" * 65)
    print(f"Data directory : {DATA_DIR}")
    print(f"Output folder  : {OUTPUT_DIR}")
    print(f"Test cutoff    : {TEST_CUTOFF}")
    print(f"Rolling windows: {ROLLING_WINDOWS}")
    print(f"Horizons       : {list(HORIZONS.keys())}")
    print(f"Node files     : {len(files)}")
    print()

    all_predictions = []

    for i, path in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] Processing node {path.stem}...")

        try:
            node_predictions = build_node_predictions(path)

            if node_predictions.empty:
                print("  No eligible test observations.")
                continue

            all_predictions.append(node_predictions)

            print(
                f"  Added {len(node_predictions):,} "
                f"prediction rows."
            )

        except Exception as exc:
            print(f"  ERROR: {exc}")

    if not all_predictions:
        raise RuntimeError(
            "No predictions were generated. Check the timestamp "
            "column, power column, and test cutoff."
        )

    predictions = pd.concat(all_predictions, ignore_index=True)

    methods = (
        ["Persistence"]
        + [f"Rolling_Mean_{w}" for w in ROLLING_WINDOWS]
    )

    # -----------------------------------------------------
    # Pooled metrics
    # -----------------------------------------------------

    pooled_rows = []

    for horizon in HORIZONS:
        subset = predictions[predictions["horizon"] == horizon]

        for method in methods:
            metrics = calculate_metrics(
                subset["actual"],
                subset[method],
            )

            pooled_rows.append({
                "horizon": horizon,
                "method": method,
                **metrics,
            })

    pooled_metrics = pd.DataFrame(pooled_rows)

    # -----------------------------------------------------
    # Per-node metrics
    # -----------------------------------------------------

    node_rows = []

    for (node_id, horizon), subset in predictions.groupby(
        ["node_id", "horizon"]
    ):
        for method in methods:
            metrics = calculate_metrics(
                subset["actual"],
                subset[method],
            )

            node_rows.append({
                "node_id": node_id,
                "horizon": horizon,
                "method": method,
                **metrics,
            })

    node_metrics = pd.DataFrame(node_rows)

    # Equal-weight average of node-level metrics.
    average_node_metrics = (
        node_metrics
        .groupby(["horizon", "method"], as_index=False)
        .agg(
            MAE=("MAE", "mean"),
            RMSE=("RMSE", "mean"),
            R2=("R2", "mean"),
            nodes_evaluated=("node_id", "nunique"),
        )
    )

    # -----------------------------------------------------
    # Save results
    # -----------------------------------------------------

    predictions.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
    )

    pooled_metrics.to_csv(
        OUTPUT_DIR / "pooled_metrics.csv",
        index=False,
    )

    node_metrics.to_csv(
        OUTPUT_DIR / "node_metrics.csv",
        index=False,
    )

    average_node_metrics.to_csv(
        OUTPUT_DIR / "average_node_metrics.csv",
        index=False,
    )

    # -----------------------------------------------------
    # Print summaries
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("POOLED RESULTS")
    print("=" * 65)

    for horizon in HORIZONS:
        print(f"\n--- {horizon} ---")

        view = pooled_metrics[
            pooled_metrics["horizon"] == horizon
        ].sort_values("MAE")

        print(
            view[["method", "MAE", "RMSE", "R2", "samples"]]
            .to_string(index=False, float_format=lambda x: f"{x:.4f}")
        )

    print("\n" + "=" * 65)
    print("EQUAL-WEIGHT NODE AVERAGE")
    print("=" * 65)

    for horizon in HORIZONS:
        print(f"\n--- {horizon} ---")

        view = average_node_metrics[
            average_node_metrics["horizon"] == horizon
        ].sort_values("MAE")

        print(
            view[
                ["method", "MAE", "RMSE", "R2", "nodes_evaluated"]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)
    print(f"Results saved to: {OUTPUT_DIR}")
    print("Files:")
    print(" - pooled_metrics.csv")
    print(" - average_node_metrics.csv")
    print(" - node_metrics.csv")
    print(" - test_predictions.csv")


if __name__ == "__main__":
    main()
