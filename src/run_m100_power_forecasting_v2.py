
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "m100_sample" / "rack_0"
OUT_DIR = ROOT / "reports" / "m100_power_forecasting_v1"
MODEL_DIR = ROOT / "models" / "m100_power_forecasting_v1"

OUT_DIR = ROOT / "reports" / "m100_power_forecasting_v2"
MODEL_DIR = ROOT / "models" / "m100_power_forecasting_v2"

TARGET = "total_power_avg"

SENSORS = [
    "total_power_avg",
    "ambient_avg",
    "gpu0_core_temp_avg",
    "gpu1_core_temp_avg",
    "gpu3_core_temp_avg",
    "fan0_0_avg",
    "fan1_0_avg",
    "fan2_0_avg",
    "fan3_0_avg",
]

# Previous 15-minute observations only.
LAGS = [0, 1, 2, 4]

# Maximum interval between consecutive observations.
EXPECTED_INTERVAL = pd.Timedelta(minutes=15)

TEST_FRACTION = 0.20
MIN_TRAIN_ROWS = 500
MIN_TEST_ROWS = 100

def load_node(file):
    df = pd.read_parquet(file)

    if "timestamp" not in df.columns:
        raise ValueError(f"timestamp missing in {file.name}")

    required = [TARGET] + [
        c for c in SENSORS if c != TARGET
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing sensors in {file.name}: {missing}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce", utc=True
    )

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = (
        df.dropna(subset=["timestamp"])
        .sort_values("timestamp")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )

    # Split into continuous 15-minute segments.
    gap = df["timestamp"].diff()
    df["segment"] = (
        gap.ne(EXPECTED_INTERVAL)
    ).cumsum()

    frames = []

    for _, segment in df.groupby("segment"):
        segment = segment.copy()

        if len(segment) < 10:
            continue

        # All features use past or current observations.
        for sensor in SENSORS:
            for lag in LAGS:
                segment[f"{sensor}_lag_{lag}"] = (
                    segment[sensor].shift(lag)
                )

        # Predict the next timestamp's power.
        segment["target"] = segment[TARGET].shift(-1)

        # The timestamp of the prediction target.
        segment["target_timestamp"] = (
            segment["timestamp"].shift(-1)
        )

        frames.append(segment)

    if not frames:
        return None

    return pd.concat(frames, ignore_index=True)


def build_model(model_type):
    if model_type == "Persistence":
        # Persistence is evaluated separately.
        return None

    if model_type == "RandomForest":
        estimator = RandomForestRegressor(
            n_estimators=200,
            max_depth=18,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=42
        )

    elif model_type == "HistGradientBoosting":
        estimator = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.06,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42
        )

    elif model_type == "XGBoost":
        try:
            from xgboost import XGBRegressor

            estimator = XGBRegressor(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                n_jobs=-1,
                random_state=42
            )
        except ImportError:
            print("XGBoost not installed. Skipping.")
            return None

    else:
        raise ValueError(model_type)

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", estimator)
    ])


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": (
            r2_score(y_true, y_pred)
            if len(y_true) > 1 else np.nan
        )
    }


all_predictions = []
all_metrics = []
node_summary = []

files = sorted(DATA_DIR.glob("*.parquet"))

if not files:
    raise FileNotFoundError(DATA_DIR)

for file in files:
    node = file.stem
    print(f"\nProcessing node {node}")

    data = load_node(file)

    if data is None:
        print("No usable continuous segments.")
        continue

    feature_cols = [
        f"{sensor}_lag_{lag}"
        for sensor in SENSORS
        for lag in LAGS
    ]

    data = data.dropna(
        subset=["target", "target_timestamp"]
    ).copy()

    data = data.sort_values("timestamp").reset_index(drop=True)

    # Chronological split by target timestamp.
    split_position = int(len(data) * (1 - TEST_FRACTION))

    train = data.iloc[:split_position].copy()
    test = data.iloc[split_position:].copy()

    train = train.dropna(subset=["target"])
    test = test.dropna(subset=["target"])

    if (
        len(train) < MIN_TRAIN_ROWS
        or len(test) < MIN_TEST_ROWS
    ):
        print("Insufficient rows. Skipping node.")
        continue

    X_train = train[feature_cols]
    y_train = train["target"]

    X_test = test[feature_cols]
    y_test = test["target"]

    # Require at least one usable lagged feature per row.
    usable_train = X_train.notna().any(axis=1)
    usable_test = X_test.notna().any(axis=1)

    X_train = X_train.loc[usable_train]
    y_train = y_train.loc[usable_train]

    X_test = X_test.loc[usable_test]
    y_test = y_test.loc[usable_test]

    if len(X_train) < MIN_TRAIN_ROWS or len(X_test) < MIN_TEST_ROWS:
        print("Insufficient usable features. Skipping.")
        continue

    # Persistence: next power = latest observed power.
    persistence = test.loc[X_test.index, f"{TARGET}_lag_0"]

    valid_persistence = persistence.notna()
    if valid_persistence.sum() > 0:
        metrics = calculate_metrics(
            y_test.loc[valid_persistence],
            persistence.loc[valid_persistence]
        )

        all_metrics.append({
            "node": node,
            "model": "Persistence",
            "train_rows": len(X_train),
            "test_rows": int(valid_persistence.sum()),
            **metrics
        })

        for idx in persistence.index[valid_persistence]:
            all_predictions.append({
                "node": node,
                "model": "Persistence",
                "timestamp": test.loc[idx, "target_timestamp"],
                "actual": y_test.loc[idx],
                "predicted": persistence.loc[idx]
            })

    for model_name in [
        "RandomForest",
        "HistGradientBoosting",
        "XGBoost"
    ]:
        print(f"Training {model_name}")

        model = build_model(model_name)
        if model is None:
            continue

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        metrics = calculate_metrics(y_test, predictions)

        all_metrics.append({
            "node": node,
            "model": model_name,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            **metrics
        })

        for i, idx in enumerate(X_test.index):
            all_predictions.append({
                "node": node,
                "model": model_name,
                "timestamp": test.loc[idx, "target_timestamp"],
                "actual": y_test.loc[idx],
                "predicted": predictions[i]
            })

        model_path = MODEL_DIR / f"node_{node}_{model_name}.joblib"
        joblib.dump(model, model_path)

    node_summary.append({
        "node": node,
        "train_rows": len(X_train),
        "test_rows": len(X_test)
    })

    print(
        f"Training rows: {len(X_train)}, "
        f"Testing rows: {len(X_test)}"
    )

metrics_df = pd.DataFrame(all_metrics)
predictions_df = pd.DataFrame(all_predictions)
node_df = pd.DataFrame(node_summary)

metrics_df.to_csv(OUT_DIR / "node_model_metrics.csv", index=False)
predictions_df.to_csv(OUT_DIR / "test_predictions.csv", index=False)
node_df.to_csv(OUT_DIR / "node_sample_counts.csv", index=False)

if not metrics_df.empty:
    # Macro-average across nodes. Each node receives equal weight.
    aggregate = (
        metrics_df.groupby("model")
        .agg(
            nodes=("node", "nunique"),
            mean_MAE=("MAE", "mean"),
            std_MAE=("MAE", "std"),
            mean_RMSE=("RMSE", "mean"),
            std_RMSE=("RMSE", "std"),
            mean_R2=("R2", "mean"),
            std_R2=("R2", "std")
        )
        .reset_index()
    )

    aggregate.to_csv(
        OUT_DIR / "aggregate_model_metrics.csv",
        index=False
    )

    print("\nAGGREGATE RESULTS")
    print(aggregate.to_string(index=False))

print("\nNODE SAMPLE COUNTS")
print(node_df.to_string(index=False))

print(f"\nResults saved to: {OUT_DIR}")
print(f"Models saved to: {MODEL_DIR}")
