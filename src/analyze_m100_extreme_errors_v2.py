
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "m100_sample" / "rack_0"

INPUT_DIR = (
    ROOT
    / "reports"
    / "m100_rolling_window_optimization_v2"
)

PREDICTION_FILE = INPUT_DIR / "all_predictions.csv"
SELECTION_FILE = INPUT_DIR / "selected_methods.csv"

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "m100_extreme_error_analysis_v2"
)

POWER_COL = "total_power_avg"

SENSOR_COLS = [
    "total_power_avg",
    "total_power_max",
    "ambient_avg",
    "fan0_0_avg",
    "fan1_0_avg",
    "fan2_0_avg",
    "fan3_0_avg",
    "gpu0_core_temp_avg",
    "gpu1_core_temp_avg",
    "gpu3_core_temp_avg",
]

TOP_PERCENT = 1.0

HORIZONS = ["15min", "30min", "60min"]


# =========================================================
# TIMESTAMP HELPERS
# =========================================================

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

    for col in candidates:
        if col in columns:
            return col

    return None


# =========================================================
# LOAD PREDICTIONS
# =========================================================

def load_predictions():

    print("\nLoading prediction results...")

    if not PREDICTION_FILE.exists():
        raise FileNotFoundError(PREDICTION_FILE)

    if not SELECTION_FILE.exists():
        raise FileNotFoundError(SELECTION_FILE)

    predictions = pd.read_csv(PREDICTION_FILE)

    required = [
        "node_id",
        "segment_id",
        "target_timestamp",
        "horizon",
        "period",
        "actual",
        "Persistence",
    ]

    missing = [
        col for col in required
        if col not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    predictions["node_id"] = (
        predictions["node_id"].astype(str)
    )

    predictions["horizon"] = (
        predictions["horizon"].astype(str)
    )

    predictions["period"] = (
        predictions["period"].astype(str)
    )

    predictions["target_timestamp"] = pd.to_datetime(
        predictions["target_timestamp"],
        utc=True,
        errors="coerce",
    )

    numeric_columns = [
        col for col in predictions.columns
        if col == "actual"
        or col == "Persistence"
        or col.startswith("Rolling_Mean_")
    ]

    for col in numeric_columns:
        predictions[col] = pd.to_numeric(
            predictions[col],
            errors="coerce",
        )

    predictions = predictions.dropna(
        subset=[
            "node_id",
            "target_timestamp",
            "actual",
            "Persistence",
        ]
    )

    selections = pd.read_csv(SELECTION_FILE)

    selection_map = dict(
        zip(
            selections["horizon"].astype(str),
            selections["selected_method"].astype(str),
        )
    )

    print(
        f"Total prediction rows: {len(predictions):,}"
    )

    print(
        f"Nodes: {predictions['node_id'].nunique()}"
    )

    print(
        f"Selected methods: {selection_map}"
    )

    # Important: all analyses in this script use test data only.
    test_predictions = predictions[
        predictions["period"] == "test"
    ].copy()

    if test_predictions.empty:
        raise RuntimeError(
            "No final test observations found."
        )

    print(
        f"Final test prediction rows: "
        f"{len(test_predictions):,}"
    )

    return test_predictions, selection_map


# =========================================================
# LOAD SENSOR DATA
# =========================================================

def load_node_sensors(path):

    try:
        import pyarrow.parquet as pq

        available_columns = pq.read_schema(path).names

        timestamp_col = find_timestamp_column(
            available_columns
        )

        if timestamp_col is None:
            raise ValueError(
                f"No timestamp column in {path.name}"
            )

        selected_columns = [
            timestamp_col
        ] + [
            col for col in SENSOR_COLS
            if col in available_columns
        ]

        df = pd.read_parquet(
            path,
            columns=selected_columns,
        )

    except Exception:
        df = pd.read_parquet(path)

    timestamp_col = find_timestamp_column(
        df.columns
    )

    if timestamp_col is None:
        raise ValueError(
            f"Timestamp column missing in {path.name}"
        )

    result = pd.DataFrame()

    result["target_timestamp"] = pd.to_datetime(
        df[timestamp_col],
        utc=True,
        errors="coerce",
    )

    available_sensors = []

    for col in SENSOR_COLS:

        if col in df.columns:

            result[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

            available_sensors.append(col)

    result = result.dropna(
        subset=["target_timestamp"]
    )

    result = result.sort_values(
        "target_timestamp"
    )

    result = result.drop_duplicates(
        subset=["target_timestamp"],
        keep="first",
    )

    # Calculate changes only for consecutive 15-minute readings.
    if POWER_COL in result.columns:

        time_diff = result[
            "target_timestamp"
        ].diff()

        result["power_change_15m"] = (
            result[POWER_COL]
            .diff()
            .where(
                time_diff == pd.Timedelta(minutes=15)
            )
        )

    return result.reset_index(drop=True)


# =========================================================
# JOIN SENSOR DATA
# =========================================================

def add_sensor_context(predictions):

    print("\nJoining sensor context...")

    files = sorted(
        DATA_DIR.glob("*.parquet")
    )

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {DATA_DIR}"
        )

    results = []

    for i, path in enumerate(files, start=1):

        node_id = path.stem

        node_predictions = predictions[
            predictions["node_id"] == node_id
        ].copy()

        if node_predictions.empty:
            continue

        print(
            f"[{i}/{len(files)}] Joining node {node_id}..."
        )

        sensors = load_node_sensors(path)

        merged = node_predictions.merge(
            sensors,
            on="target_timestamp",
            how="left",
            validate="many_to_one",
        )

        results.append(merged)

    if not results:
        raise RuntimeError(
            "No sensor data could be joined."
        )

    result = pd.concat(
        results,
        ignore_index=True,
    )

    print(
        f"Joined prediction rows: {len(result):,}"
    )

    return result


# =========================================================
# IDENTIFY EXTREME ERRORS
# =========================================================

def identify_extreme_errors(
    data,
    selection_map,
):

    print("\nIdentifying test-period extreme errors...")

    records = []

    for horizon in HORIZONS:

        selected_method = selection_map.get(horizon)

        if selected_method is None:
            print(
                f"Skipping {horizon}: no selected method."
            )
            continue

        subset = data[
            data["horizon"] == horizon
        ].copy()

        if subset.empty:
            continue

        methods = list(dict.fromkeys([
            "Persistence",
            selected_method,
        ]))

        for method in methods:

            if method not in subset.columns:
                continue

            current = subset.copy()

            current["absolute_error"] = (
                current["actual"] - current[method]
            ).abs()

            current["squared_error"] = (
                current["absolute_error"] ** 2
            )

            # Calculate threshold independently for each method
            # and horizon on the final test period.
            threshold = current[
                "absolute_error"
            ].quantile(
                1 - TOP_PERCENT / 100
            )

            current["extreme_threshold"] = threshold

            current["method"] = method

            current["is_extreme"] = (
                current["absolute_error"] >= threshold
            )

            extreme = current[
                current["is_extreme"]
            ].copy()

            records.append(extreme)

            print(
                f"{horizon} | {method} | "
                f"threshold={threshold:.4f} | "
                f"extreme events={len(extreme):,}"
            )

    if not records:
        raise RuntimeError(
            "No extreme errors were identified."
        )

    return pd.concat(
        records,
        ignore_index=True,
    )


# =========================================================
# NODE ERROR CONTRIBUTION
# =========================================================

def calculate_node_contribution(
    extreme,
    full_data,
):

    print("\nCalculating node error contributions...")

    rows = []

    for (horizon, method), group in extreme.groupby(
        ["horizon", "method"]
    ):

        all_group = full_data[
            full_data["horizon"] == horizon
        ].copy()

        if method not in all_group.columns:
            continue

        all_group["squared_error"] = (
            all_group["actual"] - all_group[method]
        ) ** 2

        total_all_error = (
            all_group["squared_error"].sum()
        )

        extreme_error = (
            group["squared_error"].sum()
        )

        node_error = (
            group.groupby("node_id")["squared_error"]
            .agg(
                extreme_squared_error="sum",
                extreme_events="count",
            )
            .reset_index()
        )

        node_error["share_of_extreme_error"] = (
            node_error["extreme_squared_error"]
            / extreme_error
            if extreme_error > 0 else np.nan
        )

        node_error["share_of_all_squared_error"] = (
            node_error["extreme_squared_error"]
            / total_all_error
            if total_all_error > 0 else np.nan
        )

        node_error["horizon"] = horizon
        node_error["method"] = method

        rows.append(node_error)

    if not rows:
        return pd.DataFrame()

    return pd.concat(
        rows,
        ignore_index=True,
    )


# =========================================================
# SENSOR CONDITION COMPARISON
# =========================================================

def compare_sensor_conditions(
    extreme,
    full_data,
):

    print("\nComparing extreme and non-extreme sensor readings...")

    sensor_cols = [
        col for col in SENSOR_COLS
        if col in full_data.columns
    ]

    rows = []

    for (horizon, method), group in extreme.groupby(
        ["horizon", "method"]
    ):

        normal = full_data[
            full_data["horizon"] == horizon
        ].copy()

        if method not in normal.columns:
            continue

        normal["absolute_error"] = (
            normal["actual"] - normal[method]
        ).abs()

        threshold = normal[
            "absolute_error"
        ].quantile(0.99)

        # Remove extreme observations from comparison group.
        normal = normal[
            normal["absolute_error"] < threshold
        ].copy()

        for sensor in sensor_cols:

            extreme_values = pd.to_numeric(
                group[sensor],
                errors="coerce",
            ).dropna()

            normal_values = pd.to_numeric(
                normal[sensor],
                errors="coerce",
            ).dropna()

            if (
                extreme_values.empty
                or normal_values.empty
            ):
                continue

            extreme_mean = extreme_values.mean()
            normal_mean = normal_values.mean()

            difference_percent = (
                (extreme_mean - normal_mean)
                / abs(normal_mean) * 100
                if normal_mean != 0
                else np.nan
            )

            rows.append({
                "horizon": horizon,
                "method": method,
                "sensor": sensor,

                "extreme_count": len(extreme_values),
                "normal_count": len(normal_values),

                "extreme_mean": extreme_mean,
                "normal_mean": normal_mean,

                "mean_difference": (
                    extreme_mean - normal_mean
                ),

                "mean_difference_percent": (
                    difference_percent
                ),

                "extreme_median": (
                    extreme_values.median()
                ),

                "normal_median": (
                    normal_values.median()
                ),

                "extreme_p95": (
                    extreme_values.quantile(0.95)
                ),

                "normal_p95": (
                    normal_values.quantile(0.95)
                ),
            })

    return pd.DataFrame(rows)


# =========================================================
# POWER CHANGE ANALYSIS
# =========================================================

def compare_power_changes(extreme):

    print("\nAnalyzing consecutive power changes...")

    if "power_change_15m" not in extreme.columns:
        return pd.DataFrame()

    rows = []

    for (horizon, method), group in extreme.groupby(
        ["horizon", "method"]
    ):

        values = group[
            "power_change_15m"
        ].dropna()

        rows.append({
            "horizon": horizon,
            "method": method,

            "extreme_events": len(group),

            "events_with_consecutive_power": len(values),

            "mean_absolute_power_change": (
                values.abs().mean()
            ),

            "median_absolute_power_change": (
                values.abs().median()
            ),

            "p95_absolute_power_change": (
                values.abs().quantile(0.95)
            ),
        })

    return pd.DataFrame(rows)


# =========================================================
# EXTREME ERROR SUMMARY
# =========================================================

def calculate_extreme_summary(extreme):

    rows = []

    for (horizon, method), group in extreme.groupby(
        ["horizon", "method"]
    ):

        rows.append({
            "horizon": horizon,
            "method": method,

            "extreme_events": len(group),

            "mean_absolute_error": (
                group["absolute_error"].mean()
            ),

            "median_absolute_error": (
                group["absolute_error"].median()
            ),

            "p95_absolute_error": (
                group["absolute_error"].quantile(0.95)
            ),

            "maximum_absolute_error": (
                group["absolute_error"].max()
            ),

            "mean_actual_power": (
                group["actual"].mean()
            ),

            "median_actual_power": (
                group["actual"].median()
            ),

            "mean_predicted_power": (
                group["method"].iloc[0]
                if False else np.nan
            ),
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

    print("=" * 70)
    print(
        "M100 EXTREME ERROR AND OPERATING REGIME ANALYSIS V2"
    )
    print("=" * 70)

    # Load only final test predictions.
    predictions, selection_map = load_predictions()

    # Attach actual sensor readings.
    data = add_sensor_context(predictions)

    # Identify top 1% test errors.
    extreme = identify_extreme_errors(
        data,
        selection_map,
    )

    # Node contributions.
    node_contribution = calculate_node_contribution(
        extreme,
        data,
    )

    # Extreme vs non-extreme sensor comparison.
    sensor_comparison = compare_sensor_conditions(
        extreme,
        data,
    )

    # Consecutive power changes.
    power_changes = compare_power_changes(
        extreme
    )

    # Extreme error summary.
    extreme_summary = calculate_extreme_summary(
        extreme
    )

    # -----------------------------------------------------
    # SAVE OUTPUTS
    # -----------------------------------------------------

    outputs = {
        "extreme_error_events.csv": extreme,

        "node_error_contribution.csv":
            node_contribution,

        "extreme_sensor_comparison.csv":
            sensor_comparison,

        "extreme_power_change_analysis.csv":
            power_changes,

        "extreme_error_summary.csv":
            extreme_summary,
    }

    for filename, df in outputs.items():

        df.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

    # -----------------------------------------------------
    # PRINT RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("EXTREME ERROR SUMMARY")
    print("=" * 70)

    print(
        extreme_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n" + "=" * 70)
    print("TOP NODE ERROR CONTRIBUTIONS")
    print("=" * 70)

    if not node_contribution.empty:

        for (horizon, method), group in (
            node_contribution.groupby(
                ["horizon", "method"]
            )
        ):

            print(
                f"\n--- {horizon} | {method} ---"
            )

            view = group.sort_values(
                "share_of_all_squared_error",
                ascending=False,
            ).head(5)

            print(
                view.to_string(
                    index=False,
                    float_format=lambda x: f"{x:.4f}",
                )
            )

    print("\n" + "=" * 70)
    print("EXTREME VS NON-EXTREME SENSOR CONDITIONS")
    print("=" * 70)

    if not sensor_comparison.empty:

        print(
            sensor_comparison.to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    print("\n" + "=" * 70)
    print("POWER CHANGE DURING EXTREME ERRORS")
    print("=" * 70)

    if not power_changes.empty:

        print(
            power_changes.to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    print("\n" + "=" * 70)
    print("V2 EXPERIMENT COMPLETED")
    print("=" * 70)

    print(f"Reports saved to: {OUTPUT_DIR}")

    for filename in outputs:
        print(f" - {filename}")


if __name__ == "__main__":
    main()
