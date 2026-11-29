
from pathlib import Path
import gc
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "m100_sample" / "rack_0"
REPORT_DIR = ROOT / "reports" / "m100_multi_horizon_v2"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

POWER = "total_power_avg"
FREQ = pd.Timedelta(minutes=15)

HORIZONS = {
    "15min": 1,
    "30min": 2,
    "60min": 4,
}

POWER_LAGS = [0, 1, 2, 4]

TEMP_FEATURES = [
    "ambient_avg",
    "gpu0_core_temp_avg",
    "gpu1_core_temp_avg",
    "gpu3_core_temp_avg",
]

FAN_FEATURES = [
    "fan0_0_avg",
    "fan1_0_avg",
    "fan2_0_avg",
    "fan3_0_avg",
]

TRAIN_FRACTION = 0.80
MIN_TRAIN_ROWS = 100
MIN_TEST_ROWS = 30

POWER_FEATURES = [
    f"power_lag_{lag}" for lag in POWER_LAGS
]

# =========================================================
# TIMESTAMP DETECTION
# =========================================================

def find_timestamp(df):

    candidates = [
        "timestamp", "Timestamp",
        "time", "Time",
        "datetime", "Datetime",
        "date",
    ]

    for col in candidates:
        if col in df.columns:
            parsed = pd.to_datetime(
                df[col], errors="coerce", utc=True
            )

            if parsed.notna().mean() > 0.90:
                return parsed

    for col in df.columns:
        if col == POWER:
            continue

        parsed = pd.to_datetime(
            df[col], errors="coerce", utc=True
        )

        if parsed.notna().mean() > 0.90:
            return parsed

    raise ValueError("Timestamp column not identified")


# =========================================================
# LOAD ONLY REQUIRED COLUMNS
# =========================================================

def load_node(path):

    # Read only the required measurements.
    required = [
        POWER,
        *TEMP_FEATURES,
        *FAN_FEATURES,
    ]

    # First inspect schema to identify available columns.
    schema = pd.read_parquet(path, engine="pyarrow")
    available = [col for col in required if col in schema.columns]

    # Identify timestamp column.
    timestamp_candidates = [
        "timestamp", "Timestamp",
        "time", "Time",
        "datetime", "Datetime",
        "date",
    ]

    timestamp_col = next(
        (c for c in timestamp_candidates if c in schema.columns),
        None
    )

    if timestamp_col is None:
        # Use the first non-measurement column that parses as datetime.
        for col in schema.columns:
            if col in required:
                continue

            test = pd.read_parquet(
                path, columns=[col], engine="pyarrow"
            )

            parsed = pd.to_datetime(
                test[col], errors="coerce", utc=True
            )

            if parsed.notna().mean() > 0.90:
                timestamp_col = col
                break

    if timestamp_col is None:
        raise ValueError("Could not identify timestamp column")

    if POWER not in available:
        raise ValueError(f"{POWER} missing from {path.name}")

    columns_to_read = [timestamp_col] + available

    df = pd.read_parquet(
        path,
        columns=columns_to_read,
        engine="pyarrow",
    )

    df["_timestamp"] = pd.to_datetime(
        df[timestamp_col], errors="coerce", utc=True
    )

    if timestamp_col != "_timestamp":
        df.drop(columns=[timestamp_col], inplace=True)

    df.dropna(subset=["_timestamp"], inplace=True)

    df.sort_values("_timestamp", inplace=True)
    df.drop_duplicates("_timestamp", keep="first", inplace=True)
    df.reset_index(drop=True, inplace=True)

    for col in available:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        ).astype("float32")

    # Keep only columns required by this experiment.
    keep = ["_timestamp", POWER] + [
        col for col in TEMP_FEATURES + FAN_FEATURES
        if col in df.columns
    ]

    df = df[keep]

    return df


# =========================================================
# CREATE CONTIGUOUS SEGMENTS
# =========================================================

def get_segments(df):

    gaps = df["_timestamp"].diff()

    # A new segment begins whenever the interval is not 15 minutes.
    segment_ids = gaps.ne(FREQ).cumsum()

    segments = []

    for _, part in df.groupby(segment_ids, sort=False):

        if len(part) >= 6:
            segments.append(part.copy())

    return segments


# =========================================================
# BUILD FEATURES AND TARGETS
# =========================================================

def build_samples(df):

    samples = []

    for segment in get_segments(df):

        # Power history.
        for lag in POWER_LAGS:
            segment[f"power_lag_{lag}"] = (
                segment[POWER].shift(lag)
            )

        # Future targets.
        for horizon_name, steps in HORIZONS.items():

            segment[f"target_{horizon_name}"] = (
                segment[POWER].shift(-steps)
            )

            segment[f"target_time_{horizon_name}"] = (
                segment["_timestamp"].shift(-steps)
            )

        # Require complete power history.
        history_valid = segment[
            POWER_FEATURES
        ].notna().all(axis=1)

        segment = segment.loc[history_valid]

        if not segment.empty:
            samples.append(segment.copy())

    if not samples:
        return pd.DataFrame()

    return pd.concat(samples, ignore_index=True)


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


# =========================================================
# MODEL
# =========================================================

def create_model():

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "model",
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=42,
            )
        ),
    ])


# =========================================================
# DETERMINE COMMON CHRONOLOGICAL CUTOFF
# =========================================================

def find_common_cutoff(files):

    # Find the common cutoff from the timestamps of all nodes.
    # This avoids retaining the full sensor dataset in memory.
    all_times = []

    for path in files:

        df = load_node(path)

        valid_times = df["_timestamp"].dropna()

        if not valid_times.empty:
            all_times.append(valid_times.to_numpy())

        del df
        gc.collect()

    if not all_times:
        raise RuntimeError("No timestamps found")

    unique_times = np.unique(
        np.concatenate(all_times)
    )

    cutoff_index = int(
        len(unique_times) * TRAIN_FRACTION
    )

    cutoff = pd.Timestamp(
        unique_times[cutoff_index]
    )

    return cutoff


# =========================================================
# PROCESS ONE NODE
# =========================================================

def process_node(path, cutoff):

    node_id = path.stem

    print(f"\nProcessing node {node_id}")

    df = load_node(path)

    samples = build_samples(df)

    del df
    gc.collect()

    if samples.empty:
        print("No valid samples. Skipping.")
        return [], []

    node_results = []
    node_predictions = []

    # -----------------------------------------------------
    # Each forecasting horizon
    # -----------------------------------------------------

    for horizon_name, steps in HORIZONS.items():

        target_col = f"target_{horizon_name}"
        target_time_col = f"target_time_{horizon_name}"

        # Only observations with a valid target at the
        # exact requested horizon.
        valid = samples[target_col].notna()

        valid &= samples[target_time_col].notna()

        valid &= (
            samples[target_time_col]
            - samples["_timestamp"]
        ) == steps * FREQ

        horizon_data = samples.loc[valid]

        if horizon_data.empty:
            continue

        train_mask = (
            horizon_data[target_time_col] < cutoff
        )

        test_mask = (
            horizon_data[target_time_col] >= cutoff
        )

        train = horizon_data.loc[train_mask]
        test = horizon_data.loc[test_mask]

        if (
            len(train) < MIN_TRAIN_ROWS
            or len(test) < MIN_TEST_ROWS
        ):
            print(
                f"{horizon_name}: insufficient train/test rows"
            )
            continue

        y_train = train[target_col]
        y_test = test[target_col]

        print(
            f"{horizon_name}: "
            f"train={len(train):,}, test={len(test):,}"
        )

        # -------------------------------------------------
        # Persistence baseline
        # -------------------------------------------------

        persistence_prediction = (
            test["power_lag_0"].to_numpy()
        )

        metrics = calculate_metrics(
            y_test, persistence_prediction
        )

        node_results.append({
            "horizon": horizon_name,
            "node_id": node_id,
            "experiment": "Persistence",
            **metrics,
        })

        node_predictions.append(pd.DataFrame({
            "horizon": horizon_name,
            "node_id": node_id,
            "target_time": test[target_time_col].to_numpy(),
            "actual": y_test.to_numpy(),
            "experiment": "Persistence",
            "prediction": persistence_prediction,
        }))

        # -------------------------------------------------
        # Power-only and combined sensor models
        # -------------------------------------------------

        available_temps = [
            col for col in TEMP_FEATURES
            if col in samples.columns
        ]

        available_fans = [
            col for col in FAN_FEATURES
            if col in samples.columns
        ]

        feature_groups = {
            "Power_only": POWER_FEATURES,

            "Power_Temperature_Fan": (
                POWER_FEATURES
                + available_temps
                + available_fans
            ),
        }

        for experiment, features in feature_groups.items():

            model = create_model()

            model.fit(
                train[features],
                y_train
            )

            predictions = model.predict(
                test[features]
            )

            metrics = calculate_metrics(
                y_test, predictions
            )

            node_results.append({
                "horizon": horizon_name,
                "node_id": node_id,
                "experiment": experiment,
                **metrics,
            })

            node_predictions.append(pd.DataFrame({
                "horizon": horizon_name,
                "node_id": node_id,
                "target_time": test[target_time_col].to_numpy(),
                "actual": y_test.to_numpy(),
                "experiment": experiment,
                "prediction": predictions,
            }))

            print(
                f"  {experiment}: "
                f"MAE={metrics['MAE']:.4f}, "
                f"RMSE={metrics['RMSE']:.4f}, "
                f"R2={metrics['R2']:.4f}"
            )

        del train, test, horizon_data
        gc.collect()

    del samples
    gc.collect()

    return node_results, node_predictions


# =========================================================
# MAIN
# =========================================================

def main():

    files = sorted(DATA_DIR.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {DATA_DIR}"
        )

    print("Found", len(files), "node files")

    # Determine one common chronological cutoff.
    cutoff = find_common_cutoff(files)

    print("\nCommon chronological cutoff:", cutoff)

    all_results = []
    all_predictions = []

    # Process one node at a time.
    for path in files:

        results, predictions = process_node(
            path, cutoff
        )

        all_results.extend(results)
        all_predictions.extend(predictions)

        # Save after each node to preserve completed work.
        if all_results:

            results_df = pd.DataFrame(all_results)

            results_df.to_csv(
                REPORT_DIR / "node_multi_horizon_metrics.csv",
                index=False
            )

        if all_predictions:

            predictions_df = pd.concat(
                all_predictions,
                ignore_index=True
            )

            predictions_df.to_csv(
                REPORT_DIR / "test_predictions.csv",
                index=False
            )

            del predictions_df

        gc.collect()

    if not all_results or not all_predictions:
        raise RuntimeError("No model results were generated")

    # -----------------------------------------------------
    # FINAL NODE RESULTS
    # -----------------------------------------------------

    results_df = pd.DataFrame(all_results)

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    # -----------------------------------------------------
    # POOLED METRICS
    # -----------------------------------------------------

    pooled_results = []

    for (horizon, experiment), group in predictions_df.groupby(
        ["horizon", "experiment"]
    ):

        metrics = calculate_metrics(
            group["actual"],
            group["prediction"]
        )

        pooled_results.append({
            "horizon": horizon,
            "experiment": experiment,
            **metrics,
        })

    pooled_df = pd.DataFrame(pooled_results)

    # Save final outputs.
    results_df.to_csv(
        REPORT_DIR / "node_multi_horizon_metrics.csv",
        index=False
    )

    predictions_df.to_csv(
        REPORT_DIR / "test_predictions.csv",
        index=False
    )

    pooled_df.to_csv(
        REPORT_DIR / "pooled_multi_horizon_metrics.csv",
        index=False
    )

    # -----------------------------------------------------
    # DISPLAY RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL POOLED MULTI-HORIZON RESULTS")
    print("=" * 70)

    for horizon in HORIZONS:

        print(f"\n--- {horizon} ---")

        subset = pooled_df[
            pooled_df["horizon"] == horizon
        ]

        print(
            subset[
                [
                    "experiment",
                    "MAE",
                    "RMSE",
                    "R2",
                    "samples",
                ]
            ].to_string(index=False)
        )

    print("\nResults saved to:")
    print(REPORT_DIR)


if __name__ == "__main__":
    main()
