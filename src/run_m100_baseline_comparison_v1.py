
from pathlib import Path
import gc
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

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

REPORT_DIR = ROOT / "reports" / "m100_baseline_comparison_v1"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

POWER = "total_power_avg"

FREQ = pd.Timedelta(minutes=15)

STEPS_PER_HOUR = 4
STEPS_PER_DAY = 96

HORIZONS = {
    "15min": 1,
    "30min": 2,
    "60min": 4,
}

POWER_LAGS = [0, 1, 2, 4]

POWER_FEATURES = [
    f"power_lag_{lag}" for lag in POWER_LAGS
]

TRAIN_FRACTION = 0.80

MIN_TRAIN_ROWS = 100
MIN_TEST_ROWS = 30

# =========================================================
# TIMESTAMP DETECTION
# =========================================================

def identify_timestamp_column(path):

    schema = pq.read_schema(path)
    columns = schema.names

    candidates = [
        "timestamp",
        "Timestamp",
        "time",
        "Time",
        "datetime",
        "Datetime",
        "date",
    ]

    for col in candidates:
        if col in columns:
            return col

    # Check other columns only if no standard name exists.
    for col in columns:
        if col == POWER:
            continue

        sample = pd.read_parquet(
            path,
            columns=[col],
            engine="pyarrow"
        )

        parsed = pd.to_datetime(
            sample[col],
            errors="coerce",
            utc=True
        )

        if parsed.notna().mean() > 0.90:
            return col

    raise ValueError(
        f"Timestamp column not found in {path.name}"
    )


# =========================================================
# LOAD ONE NODE
# =========================================================

def load_node(path):

    timestamp_col = identify_timestamp_column(path)

    schema = pq.read_schema(path)
    available_columns = schema.names

    if POWER not in available_columns:
        raise ValueError(
            f"{POWER} missing from {path.name}"
        )

    df = pd.read_parquet(
        path,
        columns=[timestamp_col, POWER],
        engine="pyarrow"
    )

    df["_timestamp"] = pd.to_datetime(
        df[timestamp_col],
        errors="coerce",
        utc=True
    )

    if timestamp_col != "_timestamp":
        df.drop(columns=[timestamp_col], inplace=True)

    df[POWER] = pd.to_numeric(
        df[POWER],
        errors="coerce"
    ).astype("float32")

    df.dropna(
        subset=["_timestamp"],
        inplace=True
    )

    df.sort_values(
        "_timestamp",
        inplace=True
    )

    df.drop_duplicates(
        "_timestamp",
        keep="first",
        inplace=True
    )

    df.reset_index(
        drop=True,
        inplace=True
    )

    return df


# =========================================================
# SPLIT AT MISSING TIME INTERVALS
# =========================================================

def get_segments(df):

    gaps = df["_timestamp"].diff()

    segment_ids = gaps.ne(FREQ).cumsum()

    segments = []

    for _, part in df.groupby(
        segment_ids,
        sort=False
    ):

        if len(part) >= STEPS_PER_DAY + 5:
            segments.append(
                part.copy().reset_index(drop=True)
            )

    return segments


# =========================================================
# BUILD FORECASTING SAMPLES
# =========================================================

def build_samples(df):

    all_segments = []

    for segment in get_segments(df):

        # -------------------------------------------------
        # Historical power features
        # -------------------------------------------------

        for lag in POWER_LAGS:

            segment[f"power_lag_{lag}"] = (
                segment[POWER].shift(lag)
            )

        # Four-observation rolling mean, including current.
        segment["rolling_mean_1h"] = (
            segment[POWER]
            .rolling(
                window=4,
                min_periods=4
            )
            .mean()
        )

        # -------------------------------------------------
        # Horizon-specific targets and baselines
        # -------------------------------------------------

        for horizon_name, steps in HORIZONS.items():

            target_col = f"target_{horizon_name}"

            target_time_col = (
                f"target_time_{horizon_name}"
            )

            segment[target_col] = (
                segment[POWER].shift(-steps)
            )

            segment[target_time_col] = (
                segment["_timestamp"].shift(-steps)
            )

            # 1-hour seasonal naive:
            # Value at target time minus one hour.
            #
            # For 15-min horizon: shift 3 rows.
            # For 30-min horizon: shift 2 rows.
            # For 60-min horizon: shift 0 rows.

            seasonal_1h_shift = (
                STEPS_PER_HOUR - steps
            )

            segment[
                f"seasonal_1h_{horizon_name}"
            ] = segment[POWER].shift(
                seasonal_1h_shift
            )

            # 24-hour seasonal naive:
            # Value at target time minus one day.

            seasonal_24h_shift = (
                STEPS_PER_DAY - steps
            )

            segment[
                f"seasonal_24h_{horizon_name}"
            ] = segment[POWER].shift(
                seasonal_24h_shift
            )

        # Require complete power history for ML.
        valid_history = segment[
            POWER_FEATURES
        ].notna().all(axis=1)

        segment = segment.loc[
            valid_history
        ].copy()

        if not segment.empty:
            all_segments.append(segment)

    if not all_segments:
        return pd.DataFrame()

    return pd.concat(
        all_segments,
        ignore_index=True
    )


# =========================================================
# MODEL AND METRICS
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
                random_state=42
            )
        )
    ])


def calculate_metrics(actual, predicted):

    return {
        "MAE": mean_absolute_error(
            actual,
            predicted
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        ),

        "R2": r2_score(
            actual,
            predicted
        ),

        "samples": len(actual)
    }


# =========================================================
# COMMON CHRONOLOGICAL CUTOFF
# =========================================================

def calculate_cutoff(files):

    timestamp_arrays = []

    for path in files:

        df = load_node(path)

        times = df["_timestamp"].dropna()

        timestamp_arrays.append(
            times.to_numpy()
        )

        del df
        gc.collect()

    all_times = np.unique(
        np.concatenate(timestamp_arrays)
    )

    all_times.sort()

    cutoff_index = int(
        len(all_times) * TRAIN_FRACTION
    )

    return pd.Timestamp(
        all_times[cutoff_index]
    )


# =========================================================
# PROCESS ONE NODE
# =========================================================

def process_node(path, cutoff):

    node_id = path.stem

    print("\nProcessing node:", node_id)

    df = load_node(path)

    samples = build_samples(df)

    del df
    gc.collect()

    if samples.empty:
        print("No valid samples. Skipping.")
        return [], []

    results = []
    predictions_output = []

    # -----------------------------------------------------
    # Process every horizon
    # -----------------------------------------------------

    for horizon_name, steps in HORIZONS.items():

        target_col = f"target_{horizon_name}"

        target_time_col = (
            f"target_time_{horizon_name}"
        )

        seasonal_1h_col = (
            f"seasonal_1h_{horizon_name}"
        )

        seasonal_24h_col = (
            f"seasonal_24h_{horizon_name}"
        )

        # -------------------------------------------------
        # Common evaluation rows
        # -------------------------------------------------

        valid = (
            samples[target_col].notna()
            & samples[target_time_col].notna()
            & samples[seasonal_1h_col].notna()
            & samples[seasonal_24h_col].notna()
            & samples["rolling_mean_1h"].notna()
        )

        valid &= (
            samples[target_time_col]
            - samples["_timestamp"]
        ) == steps * FREQ

        horizon_data = samples.loc[valid]

        if horizon_data.empty:
            continue

        train = horizon_data[
            horizon_data[target_time_col] < cutoff
        ]

        test = horizon_data[
            horizon_data[target_time_col] >= cutoff
        ]

        if (
            len(train) < MIN_TRAIN_ROWS
            or len(test) < MIN_TEST_ROWS
        ):
            print(
                horizon_name,
                "insufficient train/test rows"
            )
            continue

        y_train = train[target_col]
        y_test = test[target_col]

        print(
            f"\n{horizon_name}: "
            f"Train={len(train):,} "
            f"Test={len(test):,}"
        )

        # -------------------------------------------------
        # Five forecasting approaches
        # -------------------------------------------------

        prediction_methods = {

            "Persistence": (
                test["power_lag_0"].to_numpy()
            ),

            "Seasonal_Naive_1H": (
                test[seasonal_1h_col].to_numpy()
            ),

            "Seasonal_Naive_24H": (
                test[seasonal_24h_col].to_numpy()
            ),

            "Rolling_Mean_1H": (
                test["rolling_mean_1h"].to_numpy()
            )
        }

        for experiment, predicted in (
            prediction_methods.items()
        ):

            metrics = calculate_metrics(
                y_test,
                predicted
            )

            results.append({
                "horizon": horizon_name,
                "node_id": node_id,
                "experiment": experiment,
                **metrics
            })

            predictions_output.append(
                pd.DataFrame({
                    "horizon": horizon_name,
                    "node_id": node_id,
                    "target_time": (
                        test[target_time_col].to_numpy()
                    ),
                    "actual": y_test.to_numpy(),
                    "experiment": experiment,
                    "prediction": predicted
                })
            )

            print(
                f"{experiment}: "
                f"MAE={metrics['MAE']:.4f}, "
                f"RMSE={metrics['RMSE']:.4f}, "
                f"R2={metrics['R2']:.4f}"
            )

        # -------------------------------------------------
        # HistGradientBoosting
        # -------------------------------------------------

        model = create_model()

        model.fit(
            train[POWER_FEATURES],
            y_train
        )

        ml_predictions = model.predict(
            test[POWER_FEATURES]
        )

        ml_metrics = calculate_metrics(
            y_test,
            ml_predictions
        )

        results.append({
            "horizon": horizon_name,
            "node_id": node_id,
            "experiment": "HistGradientBoosting",
            **ml_metrics
        })

        predictions_output.append(
            pd.DataFrame({
                "horizon": horizon_name,
                "node_id": node_id,
                "target_time": (
                    test[target_time_col].to_numpy()
                ),
                "actual": y_test.to_numpy(),
                "experiment": "HistGradientBoosting",
                "prediction": ml_predictions
            })
        )

        print(
            f"HistGradientBoosting: "
            f"MAE={ml_metrics['MAE']:.4f}, "
            f"RMSE={ml_metrics['RMSE']:.4f}, "
            f"R2={ml_metrics['R2']:.4f}"
        )

        del model
        gc.collect()

    del samples
    gc.collect()

    return results, predictions_output


# =========================================================
# MAIN
# =========================================================

def main():

    files = sorted(
        DATA_DIR.glob("*.parquet")
    )

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {DATA_DIR}"
        )

    print("Found", len(files), "node files")

    # -----------------------------------------------------
    # Determine shared cutoff
    # -----------------------------------------------------

    cutoff = calculate_cutoff(files)

    print(
        "\nCommon chronological cutoff:",
        cutoff
    )

    all_results = []
    all_predictions = []

    # -----------------------------------------------------
    # Process nodes one at a time
    # -----------------------------------------------------

    for path in files:

        node_results, node_predictions = process_node(
            path,
            cutoff
        )

        all_results.extend(node_results)
        all_predictions.extend(node_predictions)

        # Save progress after every node.
        if all_results:

            pd.DataFrame(
                all_results
            ).to_csv(
                REPORT_DIR / "node_baseline_metrics.csv",
                index=False
            )

        if all_predictions:

            current_predictions = pd.concat(
                all_predictions,
                ignore_index=True
            )

            current_predictions.to_csv(
                REPORT_DIR / "test_predictions.csv",
                index=False
            )

            del current_predictions

        gc.collect()

    if not all_results:
        raise RuntimeError(
            "No forecasting results were generated"
        )

    # -----------------------------------------------------
    # Node-level results
    # -----------------------------------------------------

    results_df = pd.DataFrame(
        all_results
    )

    results_df.to_csv(
        REPORT_DIR / "node_baseline_metrics.csv",
        index=False
    )

    # -----------------------------------------------------
    # Predictions
    # -----------------------------------------------------

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    predictions_df.to_csv(
        REPORT_DIR / "test_predictions.csv",
        index=False
    )

    # -----------------------------------------------------
    # Pooled metrics
    # -----------------------------------------------------

    pooled_results = []

    for (horizon, experiment), group in (
        predictions_df.groupby(
            ["horizon", "experiment"]
        )
    ):

        metrics = calculate_metrics(
            group["actual"],
            group["prediction"]
        )

        pooled_results.append({
            "horizon": horizon,
            "experiment": experiment,
            **metrics
        })

    pooled_df = pd.DataFrame(
        pooled_results
    )

    pooled_df.to_csv(
        REPORT_DIR / "pooled_baseline_metrics.csv",
        index=False
    )

    # -----------------------------------------------------
    # Equal-weight average of node-level metrics
    # -----------------------------------------------------

    node_average = (
        results_df.groupby(
            ["horizon", "experiment"]
        )[["MAE", "RMSE", "R2"]]
        .mean()
        .reset_index()
    )

    node_average.to_csv(
        REPORT_DIR / "average_node_metrics.csv",
        index=False
    )

    # -----------------------------------------------------
    # Display final results
    # -----------------------------------------------------

    print("\n" + "=" * 75)
    print("POOLED BASELINE COMPARISON")
    print("=" * 75)

    for horizon in HORIZONS:

        print("\nHORIZON:", horizon)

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
                    "samples"
                ]
            ].to_string(index=False)
        )

    print("\n" + "=" * 75)
    print("EQUAL-WEIGHT AVERAGE ACROSS NODES")
    print("=" * 75)

    for horizon in HORIZONS:

        print("\nHORIZON:", horizon)

        subset = node_average[
            node_average["horizon"] == horizon
        ]

        print(
            subset.to_string(index=False)
        )

    print("\nAll results saved in:")
    print(REPORT_DIR)


if __name__ == "__main__":
    main()
