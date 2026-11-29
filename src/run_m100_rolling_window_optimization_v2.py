
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "m100_sample" / "rack_0"
OUTPUT_DIR = ROOT / "reports" / "m100_rolling_window_optimization_v2"

POWER_COL = "total_power_avg"

CADENCE = pd.Timedelta(minutes=15)
GAP_TOLERANCE = pd.Timedelta(minutes=1)

# Chronological split based on target timestamp
VALIDATION_START = pd.Timestamp("2021-10-01 00:00:00", tz="UTC")
TEST_START = pd.Timestamp("2022-04-01 11:30:00", tz="UTC")

HORIZONS = {
    "15min": 1,
    "30min": 2,
    "60min": 4,
}

ROLLING_WINDOWS = [2, 4, 8, 16, 32]

METHODS = (
    ["Persistence"]
    + [f"Rolling_Mean_{w}" for w in ROLLING_WINDOWS]
)


# =========================================================
# DATA LOADING
# =========================================================

def find_timestamp_column(columns):
    candidates = [
        "timestamp", "Timestamp",
        "time", "Time",
        "datetime", "Datetime",
        "date", "Date",
    ]

    for col in candidates:
        if col in columns:
            return col

    return None


def load_node_file(path):
    try:
        import pyarrow.parquet as pq

        columns = pq.read_schema(path).names
        timestamp_col = find_timestamp_column(columns)

        if timestamp_col and POWER_COL in columns:
            df = pd.read_parquet(
                path,
                columns=[timestamp_col, POWER_COL],
            )
        else:
            df = pd.read_parquet(path)

    except Exception:
        df = pd.read_parquet(path)

    timestamp_col = find_timestamp_column(df.columns)

    if timestamp_col:
        timestamps = pd.to_datetime(
            df[timestamp_col],
            errors="coerce",
            utc=True,
        )
    elif isinstance(df.index, pd.DatetimeIndex):
        timestamps = pd.to_datetime(
            df.index,
            errors="coerce",
            utc=True,
        )
    else:
        raise ValueError(
            f"Timestamp column not found in {path.name}"
        )

    if POWER_COL not in df.columns:
        raise ValueError(
            f"{POWER_COL} not found in {path.name}"
        )

    result = pd.DataFrame({
        "timestamp": timestamps,
        "power": pd.to_numeric(
            df[POWER_COL],
            errors="coerce",
        ),
    })

    result = result.dropna(
        subset=["timestamp", "power"]
    )

    result = result.sort_values("timestamp")
    result = result.drop_duplicates(
        subset=["timestamp"],
        keep="first",
    )

    return result.reset_index(drop=True)


# =========================================================
# SEGMENTATION AND FEATURE GENERATION
# =========================================================

def prepare_segments(df):
    df = df.copy()

    time_diff = df["timestamp"].diff()

    new_segment = (
        time_diff.isna()
        | (time_diff <= pd.Timedelta(0))
        | (time_diff > CADENCE + GAP_TOLERANCE)
    )

    df["segment_id"] = new_segment.cumsum()

    return df


def build_node_predictions(path):
    node_id = path.stem

    df = load_node_file(path)
    df = prepare_segments(df)

    results = []

    for segment_id, segment in df.groupby(
        "segment_id",
        sort=False,
    ):
        segment = segment.copy().reset_index(drop=True)

        if len(segment) < max(ROLLING_WINDOWS) + 4:
            continue

        # Only current and historical power readings are used.
        for window in ROLLING_WINDOWS:
            segment[f"rolling_{window}"] = (
                segment["power"]
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

        # Future target values for each horizon.
        for horizon, steps in HORIZONS.items():
            segment[f"target_{horizon}"] = (
                segment["power"].shift(-steps)
            )

            segment[f"target_time_{horizon}"] = (
                segment["timestamp"].shift(-steps)
            )

        # Identical eligible observations for all methods.
        required = (
            ["power"]
            + [f"rolling_{w}" for w in ROLLING_WINDOWS]
            + [f"target_{h}" for h in HORIZONS]
            + [f"target_time_{h}" for h in HORIZONS]
        )

        segment = segment.dropna(
            subset=required
        ).copy()

        if segment.empty:
            continue

        for horizon in HORIZONS:
            target_time = segment[
                f"target_time_{horizon}"
            ]

            common = pd.DataFrame({
                "node_id": node_id,
                "segment_id": segment_id,
                "input_timestamp": segment["timestamp"],
                "target_timestamp": target_time,
                "horizon": horizon,
                "actual": segment[
                    f"target_{horizon}"
                ],
                "Persistence": segment["power"],
            })

            for window in ROLLING_WINDOWS:
                common[f"Rolling_Mean_{window}"] = (
                    segment[f"rolling_{window}"]
                )

            # Assign periods using the target timestamp.
            common["period"] = np.select(
                [
                    common["target_timestamp"] < VALIDATION_START,
                    common["target_timestamp"] < TEST_START,
                ],
                [
                    "train",
                    "validation",
                ],
                default="test",
            )

            results.append(common)

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True)


# =========================================================
# METRICS
# =========================================================

def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
        "samples": len(actual),
    }


def evaluate_period(df, period):
    subset = df[df["period"] == period].copy()

    rows = []

    for horizon in HORIZONS:
        horizon_data = subset[
            subset["horizon"] == horizon
        ]

        for method in METHODS:
            if horizon_data.empty:
                continue

            metrics = calculate_metrics(
                horizon_data["actual"],
                horizon_data[method],
            )

            rows.append({
                "period": period,
                "horizon": horizon,
                "method": method,
                **metrics,
            })

    return pd.DataFrame(rows)


def evaluate_nodes(df, period):
    subset = df[df["period"] == period].copy()

    rows = []

    for (node_id, horizon), group in subset.groupby(
        ["node_id", "horizon"]
    ):
        for method in METHODS:
            metrics = calculate_metrics(
                group["actual"],
                group[method],
            )

            rows.append({
                "period": period,
                "node_id": node_id,
                "horizon": horizon,
                "method": method,
                **metrics,
            })

    return pd.DataFrame(rows)


# =========================================================
# VALIDATION-BASED SELECTION
# =========================================================

def select_best_methods(validation_metrics):
    selections = []

    for horizon in HORIZONS:
        candidates = validation_metrics[
            validation_metrics["horizon"] == horizon
        ].copy()

        if candidates.empty:
            continue

        # Primary criterion: MAE.
        # Tie-breakers: RMSE, then higher R2.
        candidates = candidates.sort_values(
            by=["MAE", "RMSE", "R2"],
            ascending=[True, True, False],
        )

        best = candidates.iloc[0]

        selections.append({
            "horizon": horizon,
            "selected_method": best["method"],
            "validation_MAE": best["MAE"],
            "validation_RMSE": best["RMSE"],
            "validation_R2": best["R2"],
        })

    return pd.DataFrame(selections)


def evaluate_selected_on_test(
    predictions,
    selections,
):
    test_data = predictions[
        predictions["period"] == "test"
    ]

    rows = []

    for _, selection in selections.iterrows():
        horizon = selection["horizon"]
        selected_method = selection["selected_method"]

        subset = test_data[
            test_data["horizon"] == horizon
        ]

        if subset.empty:
            continue

        # Evaluate selected validation method and persistence.
        methods_to_evaluate = ["Persistence"]

        if selected_method != "Persistence":
            methods_to_evaluate.append(selected_method)

        for method in methods_to_evaluate:
            metrics = calculate_metrics(
                subset["actual"],
                subset[method],
            )

            rows.append({
                "horizon": horizon,
                "method": method,
                "selected_on_validation": (
                    method == selected_method
                ),
                **metrics,
            })

    return pd.DataFrame(rows)


# =========================================================
# MAIN
# =========================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    files = sorted(DATA_DIR.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {DATA_DIR}"
        )

    print("=" * 70)
    print("M100 ROLLING-WINDOW OPTIMIZATION V2")
    print("=" * 70)

    print(f"Nodes: {len(files)}")
    print(f"Validation starts: {VALIDATION_START}")
    print(f"Test starts: {TEST_START}")
    print(f"Rolling windows: {ROLLING_WINDOWS}")
    print(f"Horizons: {list(HORIZONS)}")
    print()

    all_predictions = []

    for i, path in enumerate(files, start=1):
        print(
            f"[{i}/{len(files)}] Processing node {path.stem}..."
        )

        try:
            node_data = build_node_predictions(path)

            if node_data.empty:
                print("  No eligible observations.")
                continue

            all_predictions.append(node_data)

            print(
                f"  Generated {len(node_data):,} rows."
            )

        except Exception as exc:
            print(f"  ERROR: {exc}")

    if not all_predictions:
        raise RuntimeError(
            "No eligible predictions generated."
        )

    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    # -----------------------------------------------------
    # Split summary
    # -----------------------------------------------------

    split_summary = (
        predictions
        .groupby(["period", "horizon"])
        .agg(
            samples=("actual", "size"),
            nodes=("node_id", "nunique"),
            start_time=("target_timestamp", "min"),
            end_time=("target_timestamp", "max"),
        )
        .reset_index()
    )

    # -----------------------------------------------------
    # Validation metrics and selection
    # -----------------------------------------------------

    validation_metrics = evaluate_period(
        predictions,
        "validation",
    )

    if validation_metrics.empty:
        raise RuntimeError(
            "No validation observations. Check date ranges."
        )

    selections = select_best_methods(
        validation_metrics
    )

    # -----------------------------------------------------
    # Final test evaluation
    # -----------------------------------------------------

    selected_test_metrics = evaluate_selected_on_test(
        predictions,
        selections,
    )

    # All test candidates are saved for transparency,
    # but the primary selected result is chosen from validation.
    all_test_metrics = evaluate_period(
        predictions,
        "test",
    )

    test_node_metrics = evaluate_nodes(
        predictions,
        "test",
    )

    # -----------------------------------------------------
    # Save results
    # -----------------------------------------------------

    predictions.to_csv(
        OUTPUT_DIR / "all_predictions.csv",
        index=False,
    )

    split_summary.to_csv(
        OUTPUT_DIR / "split_summary.csv",
        index=False,
    )

    validation_metrics.to_csv(
        OUTPUT_DIR / "validation_metrics.csv",
        index=False,
    )

    selections.to_csv(
        OUTPUT_DIR / "selected_methods.csv",
        index=False,
    )

    selected_test_metrics.to_csv(
        OUTPUT_DIR / "selected_test_metrics.csv",
        index=False,
    )

    all_test_metrics.to_csv(
        OUTPUT_DIR / "all_test_candidate_metrics.csv",
        index=False,
    )

    test_node_metrics.to_csv(
        OUTPUT_DIR / "test_node_metrics.csv",
        index=False,
    )

    # -----------------------------------------------------
    # Print validation results
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("VALIDATION RESULTS")
    print("=" * 70)

    for horizon in HORIZONS:
        print(f"\n--- {horizon} ---")

        view = validation_metrics[
            validation_metrics["horizon"] == horizon
        ].sort_values("MAE")

        print(
            view[
                ["method", "MAE", "RMSE", "R2", "samples"]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    print("\n" + "=" * 70)
    print("SELECTED METHODS (VALIDATION ONLY)")
    print("=" * 70)

    print(
        selections.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # -----------------------------------------------------
    # Print final test results
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL TEST RESULTS")
    print("=" * 70)

    print(
        selected_test_metrics.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n" + "=" * 70)
    print("SPLIT SUMMARY")
    print("=" * 70)

    print(split_summary.to_string(index=False))

    print("\n" + "=" * 70)
    print("V2 EXPERIMENT COMPLETED")
    print("=" * 70)

    print(f"Results: {OUTPUT_DIR}")

    print("\nSaved files:")
    print(" - split_summary.csv")
    print(" - validation_metrics.csv")
    print(" - selected_methods.csv")
    print(" - selected_test_metrics.csv")
    print(" - all_test_candidate_metrics.csv")
    print(" - test_node_metrics.csv")
    print(" - all_predictions.csv")


if __name__ == "__main__":
    main()
