
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "pm100"
REPORT_DIR = ROOT / "reports" / "power_model_comparison_v3"

FEATURES_FILE = DATA_DIR / "pm100_job_features.csv"
ENERGY_FILE = DATA_DIR / "pm100_job_energy_candidates.csv"
PARQUET_FILE = DATA_DIR / "job_table.parquet"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TRAIN_FRACTION = 0.80

# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    print("\n[1/7] Loading PM100 data...")

    required_files = [
        FEATURES_FILE,
        ENERGY_FILE,
        PARQUET_FILE
    ]

    for file in required_files:
        if not file.exists():
            raise FileNotFoundError(f"Missing file: {file}")

    features = pd.read_csv(FEATURES_FILE)
    candidates = pd.read_csv(ENERGY_FILE)

    print("Feature dataset:", features.shape)
    print("Energy candidates:", candidates.shape)

    # Validate required columns
    required_feature_cols = [
        "job_id",
        "start_time",
        "node_power_mean",
        "num_nodes_alloc",
        "num_cores_alloc",
        "num_gpus_alloc",
        "mem_alloc"
    ]

    for col in required_feature_cols:
        if col not in features.columns:
            raise ValueError(
                f"Required column '{col}' missing from "
                f"{FEATURES_FILE.name}"
            )

    if "job_id" not in candidates.columns:
        raise ValueError(
            "job_id column not found in energy candidates file."
        )

    # Use only energy-eligible jobs
    eligible_ids = candidates["job_id"].dropna().unique()

    features["job_id"] = pd.to_numeric(
        features["job_id"], errors="coerce"
    )

    candidates["job_id"] = pd.to_numeric(
        candidates["job_id"], errors="coerce"
    )

    data = features[
        features["job_id"].isin(eligible_ids)
    ].copy()

    data = data.drop_duplicates(subset="job_id")

    print("Eligible feature rows:", len(data))

    # ========================================================
    # Load scheduling metadata from original Parquet
    # ========================================================

    print("Loading scheduling metadata from Parquet...")

    import pyarrow.parquet as pq

    metadata_columns = [
        "job_id",
        "num_cores_req",
        "num_nodes_req",
        "num_gpus_req",
        "mem_req",
        "cores_per_task",
        "num_tasks",
        "time_limit",
        "partition",
        "qos"
    ]

    metadata = pq.read_table(
        PARQUET_FILE,
        columns=metadata_columns
    ).to_pandas()

    metadata["job_id"] = pd.to_numeric(
        metadata["job_id"], errors="coerce"
    )

    data = data.merge(
        metadata,
        on="job_id",
        how="left",
        validate="one_to_one"
    )

    print("Merged dataset:", data.shape)

    # ========================================================
    # Clean target and timestamps
    # ========================================================

    data["start_time"] = pd.to_datetime(
        data["start_time"],
        errors="coerce",
        utc=True
    )

    data["node_power_mean"] = pd.to_numeric(
        data["node_power_mean"],
        errors="coerce"
    )

    data = data.dropna(
        subset=[
            "job_id",
            "start_time",
            "node_power_mean"
        ]
    )

    data = data[
        np.isfinite(data["node_power_mean"]) &
        (data["node_power_mean"] > 0)
    ].copy()

    # Calendar features are known at job-start/allocation time.
    data["start_hour"] = data["start_time"].dt.hour
    data["start_dayofweek"] = data["start_time"].dt.dayofweek
    data["start_month"] = data["start_time"].dt.month

    # Convert categorical columns to strings.
    # This prevents numerical interpretation of category codes.
    for col in ["partition", "qos"]:
        data[col] = data[col].apply(
            lambda x: np.nan if pd.isna(x) else str(x)
        )

    # Make numeric columns numeric.
    numeric_columns = [
        "num_nodes_alloc",
        "num_cores_alloc",
        "num_gpus_alloc",
        "mem_alloc",
        "num_nodes_req",
        "num_cores_req",
        "num_gpus_req",
        "mem_req",
        "cores_per_task",
        "num_tasks",
        "time_limit",
        "start_hour",
        "start_dayofweek",
        "start_month"
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data = data.sort_values(
        ["start_time", "job_id"]
    ).reset_index(drop=True)

    return data


# ============================================================
# 3. CHRONOLOGICAL TRAIN / TEST SPLIT
# ============================================================

def chronological_split(data):

    print("\n[2/7] Creating chronological split...")

    split_index = int(len(data) * TRAIN_FRACTION)

    train = data.iloc[:split_index].copy()
    test = data.iloc[split_index:].copy()

    print("Total jobs:", len(data))
    print("Training jobs:", len(train))
    print("Testing jobs:", len(test))

    print("Training period:")
    print(train["start_time"].min(), "to",
          train["start_time"].max())

    print("Testing period:")
    print(test["start_time"].min(), "to",
          test["start_time"].max())

    if train["start_time"].max() > test["start_time"].min():
        raise ValueError(
            "Chronological split failed: time leakage detected."
        )

    return train, test


# ============================================================
# 4. MODEL A: ALLOCATION-ONLY XGBOOST
# ============================================================

def train_model_a(train, test):

    print("\n[3/7] Training Model A: Allocation-only XGBoost...")

    features = [
        "num_nodes_alloc",
        "num_cores_alloc",
        "num_gpus_alloc",
        "mem_alloc",
        "start_hour",
        "start_dayofweek",
        "start_month"
    ]

    X_train = train[features]
    X_test = test[features]

    y_train = train["node_power_mean"]
    y_test = test["node_power_mean"]

    model = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "xgb",
            XGBRegressor(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                tree_method="hist"
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    return predictions


# ============================================================
# 5. MODEL B: SCHEDULING-AWARE XGBOOST
# ============================================================

def train_model_b(train, test):

    print("\n[4/7] Training Model B: Scheduling-aware XGBoost...")

    numeric_features = [
        "num_nodes_alloc",
        "num_cores_alloc",
        "num_gpus_alloc",
        "mem_alloc",

        "num_nodes_req",
        "num_cores_req",
        "num_gpus_req",
        "mem_req",

        "cores_per_task",
        "num_tasks",
        "time_limit",

        "start_hour",
        "start_dayofweek",
        "start_month"
    ]

    categorical_features = [
        "partition",
        "qos"
    ]

    all_features = numeric_features + categorical_features

    X_train = train[all_features].copy()
    X_test = test[all_features].copy()

    y_train = train["node_power_mean"]
    y_test = test["node_power_mean"]

    numeric_transformer = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        )
    ])

    categorical_transformer = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ])

    preprocessing = ColumnTransformer([
        (
            "numeric",
            numeric_transformer,
            numeric_features
        ),
        (
            "categorical",
            categorical_transformer,
            categorical_features
        )
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        (
            "xgb",
            XGBRegressor(
                n_estimators=500,
                max_depth=6,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=3,
                reg_lambda=1.0,
                objective="reg:squarederror",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                tree_method="hist"
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    return predictions


# ============================================================
# 6. MODEL C: HISTORICAL CONFIGURATION BASELINE
# ============================================================

def train_model_c(train, test):

    print(
        "\n[5/7] Creating Model C: Historical configuration baseline..."
    )

    configuration_columns = [
        "num_nodes_alloc",
        "num_cores_alloc",
        "num_gpus_alloc",
        "mem_alloc"
    ]

    train_copy = train.copy()

    # Exact configuration median using training data only.
    exact_medians = (
        train_copy.groupby(
            configuration_columns,
            dropna=False
        )["node_power_mean"]
        .median()
    )

    # Fallback: median power by allocated node count.
    node_medians = (
        train_copy.groupby(
            "num_nodes_alloc"
        )["node_power_mean"]
        .median()
    )

    global_median = train_copy["node_power_mean"].median()

    predictions = []

    for _, row in test.iterrows():

        key = tuple(
            row[col] for col in configuration_columns
        )

        prediction = exact_medians.get(key, np.nan)

        if pd.isna(prediction):
            prediction = node_medians.get(
                row["num_nodes_alloc"],
                np.nan
            )

        if pd.isna(prediction):
            prediction = global_median

        predictions.append(float(prediction))

    return np.asarray(predictions)


# ============================================================
# 7. EVALUATION
# ============================================================

def calculate_metrics(y_true, y_pred, model_name):

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(y_true, y_pred)

    return {
        "Model": model_name,
        "MAE_W": float(mae),
        "RMSE_W": float(rmse),
        "R2": float(r2)
    }


def evaluate_by_node_group(test, prediction_dict):

    print("\nGenerating node-group error analysis...")

    result = test[
        [
            "job_id",
            "start_time",
            "num_nodes_alloc",
            "node_power_mean"
        ]
    ].copy()

    result["node_group"] = pd.cut(
        result["num_nodes_alloc"],
        bins=[-np.inf, 1, 8, 16, 32, 64, 128, np.inf],
        labels=[
            "1 node",
            "2-8 nodes",
            "9-16 nodes",
            "17-32 nodes",
            "33-64 nodes",
            "65-128 nodes",
            "129+ nodes"
        ]
    )

    rows = []

    for model_name, predictions in prediction_dict.items():

        temp = result.copy()
        temp["prediction"] = predictions

        for group, group_data in temp.groupby(
            "node_group",
            observed=True
        ):

            if len(group_data) == 0:
                continue

            rows.append({
                "Model": model_name,
                "Node_Group": str(group),
                "Jobs": len(group_data),
                "MAE_W": mean_absolute_error(
                    group_data["node_power_mean"],
                    group_data["prediction"]
                ),
                "RMSE_W": np.sqrt(
                    mean_squared_error(
                        group_data["node_power_mean"],
                        group_data["prediction"]
                    )
                )
            })

    group_results = pd.DataFrame(rows)

    group_results.to_csv(
        REPORT_DIR / "node_group_error_analysis.csv",
        index=False
    )

    return group_results


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("PM100 POWER MODEL COMPARISON V3")
    print("=" * 65)

    data = load_data()

    train, test = chronological_split(data)

    y_test = test["node_power_mean"].to_numpy()

    # Train all models
    pred_a = train_model_a(train, test)
    pred_b = train_model_b(train, test)
    pred_c = train_model_c(train, test)

    prediction_dict = {
        "Allocation-only XGBoost": pred_a,
        "Scheduling-aware XGBoost": pred_b,
        "Historical configuration baseline": pred_c
    }

    print("\n[6/7] Evaluating models...")

    metrics = []

    for name, predictions in prediction_dict.items():

        metrics.append(
            calculate_metrics(
                y_test,
                predictions,
                name
            )
        )

    metrics_df = pd.DataFrame(metrics)

    metrics_df = metrics_df.sort_values(
        "RMSE_W"
    ).reset_index(drop=True)

    # Save metrics
    metrics_df.to_csv(
        REPORT_DIR / "model_comparison_metrics.csv",
        index=False
    )

    # Save held-out predictions
    predictions_df = test[
        [
            "job_id",
            "start_time",
            "num_nodes_alloc",
            "num_cores_alloc",
            "num_gpus_alloc",
            "mem_alloc",
            "node_power_mean"
        ]
    ].copy()

    predictions_df = predictions_df.rename(
        columns={
            "node_power_mean": "actual_power_w"
        }
    )

    for name, predictions in prediction_dict.items():

        safe_name = (
            name.lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        predictions_df[f"{safe_name}_prediction_w"] = predictions

        predictions_df[f"{safe_name}_absolute_error_w"] = (
            np.abs(
                predictions_df["actual_power_w"] - predictions
            )
        )

    predictions_df.to_csv(
        REPORT_DIR / "heldout_predictions.csv",
        index=False
    )

    # Node group analysis
    group_results = evaluate_by_node_group(
        test,
        prediction_dict
    )

    # Save split details and experiment configuration
    summary = {
        "experiment": "PM100 Power Model Comparison V3",
        "total_eligible_jobs": int(len(data)),
        "training_jobs": int(len(train)),
        "testing_jobs": int(len(test)),
        "training_start": str(train["start_time"].min()),
        "training_end": str(train["start_time"].max()),
        "testing_start": str(test["start_time"].min()),
        "testing_end": str(test["start_time"].max()),
        "target": "node_power_mean",
        "target_unit": "Watts",
        "split": "Chronological 80/20",
        "random_state": RANDOM_STATE,
        "features_model_a": [
            "num_nodes_alloc",
            "num_cores_alloc",
            "num_gpus_alloc",
            "mem_alloc",
            "start_hour",
            "start_dayofweek",
            "start_month"
        ],
        "additional_features_model_b": [
            "num_nodes_req",
            "num_cores_req",
            "num_gpus_req",
            "mem_req",
            "cores_per_task",
            "num_tasks",
            "time_limit",
            "partition",
            "qos"
        ],
        "excluded_features": [
            "run_time",
            "end_time",
            "submit_time",
            "eligible_time",
            "user_id",
            "power_array_statistics",
            "observed_energy"
        ],
        "interpretation": (
            "Predicted power comparison only. "
            "Not a measurement of counterfactual energy or cooling savings."
        )
    }

    with open(
        REPORT_DIR / "experiment_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n[7/7] Experiment completed.")

    print("\nMODEL COMPARISON")
    print("=" * 65)
    print(metrics_df.to_string(index=False))

    print("\nNODE GROUP ERROR ANALYSIS")
    print("=" * 65)
    print(group_results.to_string(index=False))

    print("\nBest model by RMSE:")
    print(metrics_df.iloc[0]["Model"])

    print("\nAll files saved in:")
    print(REPORT_DIR)

    print("\nGenerated files:")
    for file in sorted(REPORT_DIR.iterdir()):
        print(" -", file.name)

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
