
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# PATHS AND SETTINGS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "m100_sample" / "rack_0"
REPORT_DIR = ROOT / "reports" / "m100_ablation_v1"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

POWER = "total_power_avg"
FREQ = pd.Timedelta(minutes=15)
TRAIN_FRACTION = 0.80

POWER_LAGS = [0, 1, 2, 4]

TEMPERATURE_FEATURES = [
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

# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def find_timestamp_column(df):
    candidates = [
        "timestamp", "Timestamp", "time", "Time",
        "datetime", "Datetime", "date"
    ]

    for col in candidates:
        if col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().sum() > 0:
                return col, parsed

    # Try to identify a datetime-like column automatically.
    for col in df.columns:
        if col == POWER:
            continue
        parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().mean() > 0.90:
            return col, parsed

    raise ValueError(
        "Could not identify timestamp column. "
        f"Available columns: {list(df.columns)}"
    )


def load_node_file(path):
    df = pd.read_parquet(path)

    timestamp_col, parsed_time = find_timestamp_column(df)
    df = df.copy()
    df["_timestamp"] = parsed_time

    if POWER not in df.columns:
        raise ValueError(f"{POWER} missing in {path.name}")

    df[POWER] = pd.to_numeric(df[POWER], errors="coerce")

    sensor_cols = (
        TEMPERATURE_FEATURES + FAN_FEATURES
    )

    for col in sensor_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = (
        df.dropna(subset=["_timestamp"])
        .sort_values("_timestamp")
        .drop_duplicates("_timestamp")
        .reset_index(drop=True)
    )

    return df, timestamp_col


def make_segments(df):
    """Split at gaps; never build a forecasting window across a gap."""
    gap = df["_timestamp"].diff()
    segment_id = gap.ne(FREQ).cumsum()
    return [
        part.copy().reset_index(drop=True)
        for _, part in df.groupby(segment_id)
        if len(part) >= 6
    ]


def build_node_samples(df, node_id):
    rows = []

    for segment in make_segments(df):
        # Current power and historical power lags.
        for lag in POWER_LAGS:
            segment[f"power_lag_{lag}"] = segment[POWER].shift(lag)

        # Target is the next 15-minute power reading.
        segment["target"] = segment[POWER].shift(-1)
        segment["target_time"] = segment["_timestamp"].shift(-1)

        valid = (
            segment["target"].notna()
            & segment["power_lag_0"].notna()
            & segment["power_lag_1"].notna()
            & segment["power_lag_2"].notna()
            & segment["power_lag_4"].notna()
            & (
                segment["target_time"] - segment["_timestamp"]
                == FREQ
            )
        )

        selected = segment.loc[valid].copy()

        if selected.empty:
            continue

        selected["node_id"] = node_id
        rows.append(selected)

    if not rows:
        return pd.DataFrame()

    return pd.concat(rows, ignore_index=True)


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "samples": len(y_true),
    }


# ---------------------------------------------------------
# LOAD DATA AND BUILD SAMPLES
# ---------------------------------------------------------

files = sorted(DATA_DIR.glob("*.parquet"))

if not files:
    raise FileNotFoundError(f"No Parquet files found in {DATA_DIR}")

all_samples = []

for path in files:
    try:
        df, timestamp_col = load_node_file(path)
        node_id = path.stem

        samples = build_node_samples(df, node_id)

        if not samples.empty:
            all_samples.append(samples)
            print(
                f"Loaded node {node_id}: "
                f"{len(samples):,} forecasting samples"
            )

    except Exception as exc:
        print(f"SKIPPED {path.name}: {exc}")

if not all_samples:
    raise RuntimeError("No valid forecasting samples were created.")

data = pd.concat(all_samples, ignore_index=True)

# Use one common chronological cutoff for all nodes.
unique_times = np.sort(data["target_time"].dropna().unique())

if len(unique_times) < 10:
    raise RuntimeError("Not enough distinct timestamps for a time split.")

cutoff_index = int(len(unique_times) * TRAIN_FRACTION)
cutoff_time = pd.Timestamp(unique_times[cutoff_index])

print("\nCommon chronological cutoff:", cutoff_time)

# ---------------------------------------------------------
# FEATURE GROUPS
# ---------------------------------------------------------

power_features = [f"power_lag_{lag}" for lag in POWER_LAGS]

available_temps = [
    col for col in TEMPERATURE_FEATURES
    if col in data.columns
]

available_fans = [
    col for col in FAN_FEATURES
    if col in data.columns
]

feature_groups = {
    "A_power_only": power_features,
    "B_power_plus_temperature": power_features + available_temps,
    "C_power_temperature_fan": (
        power_features + available_temps + available_fans
    ),
}

print("\nFeatures used:")
for name, cols in feature_groups.items():
    print(f"{name}: {cols}")

# ---------------------------------------------------------
# TRAIN AND EVALUATE EACH NODE
# ---------------------------------------------------------

results = []
prediction_rows = []

for node_id, node_data in data.groupby("node_id"):

    train = node_data[node_data["target_time"] < cutoff_time].copy()
    test = node_data[node_data["target_time"] >= cutoff_time].copy()

    if len(train) < 100 or len(test) < 30:
        print(f"Skipping node {node_id}: insufficient train/test rows")
        continue

    y_train = train["target"]
    y_test = test["target"]

    # Persistence predicts the next value using the current reading.
    persistence_pred = test["power_lag_0"].to_numpy()

    persistence_metrics = calculate_metrics(
        y_test, persistence_pred
    )

    results.append({
        "node_id": node_id,
        "experiment": "Persistence",
        **persistence_metrics,
    })

    prediction_rows.append(pd.DataFrame({
        "node_id": node_id,
        "target_time": test["target_time"].to_numpy(),
        "actual": y_test.to_numpy(),
        "experiment": "Persistence",
        "prediction": persistence_pred,
    }))

    for experiment, features in feature_groups.items():

        if not features:
            continue

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=42,
            )),
        ])

        model.fit(train[features], y_train)
        predictions = model.predict(test[features])

        metrics = calculate_metrics(y_test, predictions)

        results.append({
            "node_id": node_id,
            "experiment": experiment,
            **metrics,
        })

        prediction_rows.append(pd.DataFrame({
            "node_id": node_id,
            "target_time": test["target_time"].to_numpy(),
            "actual": y_test.to_numpy(),
            "experiment": experiment,
            "prediction": predictions,
        }))

        print(
            f"Node {node_id} | {experiment} | "
            f"MAE={metrics['MAE']:.4f} | "
            f"RMSE={metrics['RMSE']:.4f} | "
            f"R2={metrics['R2']:.4f}"
        )

# ---------------------------------------------------------
# SAVE NODE RESULTS AND PREDICTIONS
# ---------------------------------------------------------

results_df = pd.DataFrame(results)
predictions_df = pd.concat(prediction_rows, ignore_index=True)

results_df.to_csv(
    REPORT_DIR / "node_ablation_metrics.csv",
    index=False
)

predictions_df.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)

# Pooled metrics use exactly the stored test predictions.
pooled_results = []

for experiment, group in predictions_df.groupby("experiment"):
    metrics = calculate_metrics(
        group["actual"], group["prediction"]
    )

    pooled_results.append({
        "experiment": experiment,
        **metrics,
    })

pooled_df = pd.DataFrame(pooled_results)
pooled_df.to_csv(
    REPORT_DIR / "pooled_ablation_metrics.csv",
    index=False
)

# ---------------------------------------------------------
# CORRECTED CONSECUTIVE-INTERVAL POWER-CHANGE AUDIT
# ---------------------------------------------------------

change_rows = []

for node_id, node_data in data.groupby("node_id"):
    # Reconstruct consecutive pairs from original sample rows.
    # A pair is valid only when both readings exist and timestamps
    # are exactly 15 minutes apart.
    ordered = node_data.sort_values("_timestamp").copy()

    # The forecasting samples contain only rows with valid lags.
    # Drop duplicate current timestamps before computing changes.
    ordered = ordered.drop_duplicates("_timestamp")

    ordered["previous_time"] = ordered["_timestamp"].shift(1)
    ordered["previous_power"] = ordered[POWER].shift(1)

    valid_pair = (
        (ordered["_timestamp"] - ordered["previous_time"] == FREQ)
        & ordered[POWER].notna()
        & ordered["previous_power"].notna()
    )

    changes = (
        ordered.loc[valid_pair, POWER]
        - ordered.loc[valid_pair, "previous_power"]
    ).abs()

    if changes.empty:
        continue

    median_change = changes.median()
    threshold = 3 * median_change

    change_rows.append({
        "node_id": node_id,
        "valid_consecutive_pairs": len(changes),
        "mean_absolute_change": changes.mean(),
        "median_absolute_change": median_change,
        "p95_absolute_change": changes.quantile(0.95),
        "large_change_threshold": threshold,
        "large_change_pct": (
            (changes > threshold).mean() * 100
            if threshold > 0 else np.nan
        ),
    })

change_df = pd.DataFrame(change_rows)
change_df.to_csv(
    REPORT_DIR / "corrected_power_change_audit.csv",
    index=False
)

print("\n========== POOLED ABLATION RESULTS ==========")
print(pooled_df.to_string(index=False))

print("\n========== CORRECTED POWER CHANGE AUDIT ==========")
print(change_df.to_string(index=False))

print("\nSaved all results to:")
print(REPORT_DIR)
