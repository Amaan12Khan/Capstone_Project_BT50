
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    fbeta_score,
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

# --------------------------------------------------
# 1. Load and sort data
# --------------------------------------------------
df = pd.read_csv(
    DATA / "cleaned_workload.csv",
    parse_dates=["Timestamp"]
)
df = df.sort_values(["Node-ID", "Timestamp"]).reset_index(drop=True)

cpu_col = "CPU usage [%]"
memory_col = "Memory usage [%]"
g = df.groupby("Node-ID", sort=False)

# --------------------------------------------------
# 2. Create features using historical observations
# --------------------------------------------------
for lag in (1, 2, 4, 8):
    df[f"cpu_lag_{lag}"] = g[cpu_col].shift(lag)

df["memory_lag_1"] = g[memory_col].shift(1)
df["memory_lag_2"] = g[memory_col].shift(2)

df["cpu_mean_4"] = g[cpu_col].transform(
    lambda s: s.rolling(4, min_periods=4).mean()
)
df["cpu_std_4"] = g[cpu_col].transform(
    lambda s: s.rolling(4, min_periods=4).std()
)
df["cpu_mean_8"] = g[cpu_col].transform(
    lambda s: s.rolling(8, min_periods=8).mean()
)

df["cpu_change_15m"] = df[cpu_col] - df["cpu_lag_1"]
df["cpu_change_30m"] = df[cpu_col] - df["cpu_lag_2"]
df["cpu_change_60m"] = df[cpu_col] - df["cpu_lag_4"]

df["hour"] = df["Timestamp"].dt.hour
df["day_of_week"] = df["Timestamp"].dt.day_of_week

df["next_cpu"] = g[cpu_col].shift(-1)
next_time = g["Timestamp"].shift(-1)

valid = (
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
    & next_time.eq(
        df["Timestamp"] + pd.Timedelta(minutes=15)
    )
)

features = [
    "cpu_usage",
    "cpu_lag_1",
    "cpu_lag_2",
    "cpu_lag_4",
    "cpu_lag_8",
    "cpu_mean_4",
    "cpu_std_4",
    "cpu_mean_8",
    "memory_usage",
    "memory_lag_1",
    "memory_lag_2",
    "cpu_change_15m",
    "cpu_change_30m",
    "cpu_change_60m",
    "hour",
    "day_of_week",
]

df = df.rename(columns={
    cpu_col: "cpu_usage",
    memory_col: "memory_usage",
})

df = df.loc[valid].dropna(
    subset=features + ["next_cpu"]
).copy()

# Only predict an onset while current CPU is below 10%.
df = df[df["cpu_usage"] < 10].copy()
df["onset"] = (df["next_cpu"] >= 10).astype(int)

print("Eligible low-current-CPU observations:", len(df))
print("Total onset events:", int(df["onset"].sum()))
print("Overall onset rate:", round(df["onset"].mean(), 6))

# --------------------------------------------------
# 3. Chronological train / validation / test split
# --------------------------------------------------
times = np.sort(df["Timestamp"].unique())
cut1 = times[int(len(times) * 0.70)]
cut2 = times[int(len(times) * 0.85)]

train = df[
    (df["Timestamp"] < cut1)
    & (df["Timestamp"] + pd.Timedelta(minutes=15) < cut1)
]
validation = df[
    (df["Timestamp"] >= cut1)
    & (df["Timestamp"] < cut2)
]
test = df[df["Timestamp"] >= cut2]

X_train, y_train = train[features], train["onset"]
X_val, y_val = validation[features], validation["onset"]
X_test, y_test = test[features], test["onset"]

print("\nTraining rows/events:", len(train), int(y_train.sum()))
print("Validation rows/events:", len(validation), int(y_val.sum()))
print("Test rows/events:", len(test), int(y_test.sum()))

if y_train.sum() == 0 or y_val.sum() == 0 or y_test.sum() == 0:
    raise ValueError(
        "At least one chronological split has no onset events. "
        "A reliable threshold comparison is not possible with this split."
    )

# --------------------------------------------------
# 4. Class-weighted models
# --------------------------------------------------
negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())
scale_pos_weight = negative_count / positive_count

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=5.0,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    ),
}

# --------------------------------------------------
# 5. Choose threshold using validation only
#    Maximize F2 to emphasize recall.
# --------------------------------------------------
thresholds = np.arange(0.05, 0.96, 0.05)
summary_rows = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)

    val_prob = model.predict_proba(X_val)[:, 1]

    threshold_scores = []
    for threshold in thresholds:
        val_pred = (val_prob >= threshold).astype(int)
        score = fbeta_score(
            y_val, val_pred, beta=2, zero_division=0
        )
        threshold_scores.append(score)

    best_index = int(np.argmax(threshold_scores))
    best_threshold = float(thresholds[best_index])

    # Threshold is selected before inspecting test performance.
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best_threshold).astype(int)

    print(f"\n{name} selected threshold: {best_threshold:.2f}")
    print("\nTest classification report:")
    print(classification_report(
        y_test, test_pred,
        labels=[0, 1],
        target_names=["No onset", "Onset"],
        zero_division=0,
    ))
    print("Test confusion matrix:")
    print(confusion_matrix(y_test, test_pred, labels=[0, 1]))

    summary_rows.append({
        "Model": name,
        "Threshold": best_threshold,
        "Test_events": int(y_test.sum()),
        "Predicted_events": int(test_pred.sum()),
        "Precision": precision_score(
            y_test, test_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, test_pred, zero_division=0
        ),
        "F2": fbeta_score(
            y_test, test_pred, beta=2, zero_division=0
        ),
        "Average_precision": average_precision_score(
            y_test, test_prob
        ),
    })

    joblib.dump(
        {
            "model": model,
            "features": features,
            "threshold": best_threshold,
            "prediction_horizon_minutes": 15,
            "onset_definition": "current CPU < 10%, next CPU >= 10%",
        },
        MODELS / f"{name.lower().replace(' ', '_')}_onset.joblib",
    )

results = pd.DataFrame(summary_rows).set_index("Model")
results.to_csv(REPORTS / "onset_detector_results.csv")

print("\n=== Final onset detector comparison ===")
print(results.round(4).to_string())
print("\nSaved:", REPORTS / "onset_detector_results.csv")
