
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

# 1. Load the original cleaned dataset
df = pd.read_csv(
    DATA / "cleaned_workload.csv",
    parse_dates=["Timestamp"],
)
df = df.sort_values(["Node-ID", "Timestamp"]).reset_index(drop=True)

cpu_col = "CPU usage [%]"
memory_col = "Memory usage [%]"

# 2. Construct historical features independently for each VM
g = df.groupby("Node-ID", sort=False)

for lag in (1, 2, 4, 8):
    df[f"cpu_lag_{lag}"] = g[cpu_col].shift(lag)

df["memory_lag_1"] = g[memory_col].shift(1)

df["cpu_mean_4"] = g[cpu_col].transform(
    lambda s: s.rolling(4, min_periods=4).mean()
)
df["cpu_std_4"] = g[cpu_col].transform(
    lambda s: s.rolling(4, min_periods=4).std()
)
df["cpu_mean_8"] = g[cpu_col].transform(
    lambda s: s.rolling(8, min_periods=8).mean()
)

df["hour"] = df["Timestamp"].dt.hour
df["day_of_week"] = df["Timestamp"].dt.day_of_week

# Predict whether the next CPU reading reaches 10%.
df["target"] = g[cpu_col].shift(-1)
next_time = g["Timestamp"].shift(-1)

valid_history = (
    g["Timestamp"].shift(1).eq(
        df["Timestamp"] - pd.Timedelta(minutes=15)
    )
    & g["Timestamp"].shift(2).eq(
        df["Timestamp"] - pd.Timedelta(minutes=30)
    )
    & g["Timestamp"].shift(4).eq(
        df["Timestamp"] - pd.Timedelta(minutes=60)
    )
    & g["Timestamp"].shift(8).eq(
        df["Timestamp"] - pd.Timedelta(minutes=120)
    )
)

valid_target = next_time.eq(
    df["Timestamp"] + pd.Timedelta(minutes=15)
)

df = df.loc[valid_history & valid_target].copy()
df = df.dropna(subset=[
    cpu_col,
    memory_col,
    "cpu_lag_1",
    "cpu_lag_2",
    "cpu_lag_4",
    "cpu_lag_8",
    "memory_lag_1",
    "cpu_mean_4",
    "cpu_std_4",
    "cpu_mean_8",
    "target",
])

df["target_spike"] = (df["target"] >= 10).astype(int)

features = [
    cpu_col,
    "cpu_lag_1",
    "cpu_lag_2",
    "cpu_lag_4",
    "cpu_lag_8",
    "cpu_mean_4",
    "cpu_std_4",
    "cpu_mean_8",
    memory_col,
    "memory_lag_1",
    "hour",
    "day_of_week",
]

# 3. Chronological split; exclude training labels crossing the cutoff
times = np.sort(df["Timestamp"].unique())
cutoff = times[int(len(times) * 0.80)]

train = df[
    (df["Timestamp"] < cutoff)
    & (df["Timestamp"] + pd.Timedelta(minutes=15) < cutoff)
]
test = df[df["Timestamp"] >= cutoff]

# Create XGBoost-compatible feature names
safe_feature_names = {
    "CPU usage [%]": "cpu_usage",
    "Memory usage [%]": "memory_usage"
}

X_train = train[features].rename(columns=safe_feature_names)
y_train = train["target_spike"]

X_test = test[features].rename(columns=safe_feature_names)
y_test = test["target_spike"]

# Update the feature list to match the renamed columns
features = X_train.columns.tolist()

print("Training rows:", len(train))
print("Testing rows:", len(test))
print("Positive training rate:", round(y_train.mean(), 4))
print("Positive test rate:", round(y_test.mean(), 4))

# 4. Baseline: predict high workload if current CPU is >= 10%
baseline = (X_test["cpu_usage"].to_numpy() >= 10).astype(int)

# 5. Train two classifiers
classifiers = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ),
}

predictions = {"Threshold baseline": baseline}

for name, model in classifiers.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    predictions[name] = model.predict(X_test)

    joblib.dump(
        {"model": model, "features": features, "threshold": 10},
        MODELS / f"{name.lower().replace(' ', '_')}_spike_detector.joblib",
    )

# 6. Evaluate classification performance
rows = []

for name, pred in predictions.items():
    rows.append({
        "Model": name,
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "Predicted_spikes": int(np.sum(pred)),
    })

    print(f"\n=== {name} ===")
    print(classification_report(
        y_test,
        pred,
        labels=[0, 1],
        target_names=["Below 10%", "At least 10%"],
        zero_division=0,
    ))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred, labels=[0, 1]))

results = pd.DataFrame(rows).set_index("Model")
results.to_csv(REPORTS / "spike_detector_results.csv")

print("\n=== Spike detector comparison ===")
print(results.round(4).to_string())
print("\nSaved:", REPORTS / "spike_detector_results.csv")


# Save test predictions for workload-transition analysis
transition_output = test[
    ["Node-ID", "Timestamp", cpu_col, "target"]
].copy()

transition_output = transition_output.rename(
    columns={
        cpu_col: "current_CPU",
        "target": "next_CPU"
    }
)

transition_output["actual_high_next"] = (
    transition_output["next_CPU"] >= 10
).astype(int)

transition_output["baseline_prediction"] = baseline

for model_name in classifiers:
    transition_output[
        f"{model_name.lower().replace(' ', '_')}_prediction"
    ] = predictions[model_name]

# A workload onset: current CPU is below 10%, next CPU reaches 10%.
transition_output["onset"] = (
    (transition_output["current_CPU"] < 10)
    & (transition_output["next_CPU"] >= 10)
)

# Evaluate only transitions from below 10% to at least 10%.
onset_data = transition_output[
    transition_output["current_CPU"] < 10
].copy()

onset_rows = []

prediction_columns = {
    "Threshold baseline": "baseline_prediction",
    "Random Forest": "random_forest_prediction",
    "XGBoost": "xgboost_prediction",
}

for model_name, pred_col in prediction_columns.items():
    actual = onset_data["actual_high_next"].to_numpy()
    predicted = onset_data[pred_col].to_numpy()

    onset_rows.append({
        "Model": model_name,
        "Actual_onsets": int(actual.sum()),
        "Predicted_onsets": int(predicted.sum()),
        "Onset_precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Onset_recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "Onset_F1": f1_score(
            actual, predicted, zero_division=0
        ),
    })

onset_results = pd.DataFrame(onset_rows).set_index("Model")
onset_results.to_csv(REPORTS / "workload_onset_results.csv")

transition_output.to_csv(
    REPORTS / "spike_test_predictions.csv",
    index=False
)

print("\n=== Low-to-high workload onset evaluation ===")
print(onset_results.round(4).to_string())
print("\nSaved:", REPORTS / "workload_onset_results.csv")
