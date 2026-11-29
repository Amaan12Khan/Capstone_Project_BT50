
from pathlib import Path
import re
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "m100_sample" / "rack_0"
OUT_DIR = ROOT / "reports" / "m100_sensor_inventory"
OUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.glob("*.parquet"))

if not files:
    raise FileNotFoundError(f"No Parquet files found in {DATA_DIR}")

column_records = []
label_records = []
sensor_records = []
node_frames = []

def sensor_category(name):
    n = name.lower()

    if "power" in n or "watt" in n:
        return "power"
    if "temp" in n or "temperature" in n:
        return "temperature"
    if "fan" in n:
        return "fan"
    if "volt" in n:
        return "voltage"
    if "gpu" in n or "gv100" in n:
        return "gpu"
    if "cpu" in n or "core" in n:
        return "cpu"
    if "memory" in n or "dimm" in n:
        return "memory"
    if n == "value":
        return "label"
    return "other"

for file in files:
    print(f"Inspecting {file.name}")

    df = pd.read_parquet(file)
    node = file.stem

    # Identify timestamp column
    timestamp_candidates = [
        c for c in df.columns
        if c.lower() in ("timestamp", "time", "datetime", "date")
    ]

    if not timestamp_candidates:
        raise ValueError(
            f"No recognizable timestamp column in {file.name}. "
            f"Columns: {list(df.columns)[:20]}"
        )

    timestamp_col = timestamp_candidates[0]
    df[timestamp_col] = pd.to_datetime(
        df[timestamp_col], errors="coerce", utc=True
    )

    # Column-level availability and numeric summaries
    for col in df.columns:
        if col == timestamp_col:
            continue

        series = df[col]
        missing_pct = series.isna().mean() * 100
        category = sensor_category(col)

        numeric = pd.to_numeric(series, errors="coerce")
        valid = numeric.dropna()

        record = {
            "node": node,
            "column": col,
            "category": category,
            "missing_pct": missing_pct,
            "numeric_count": len(valid),
            "unique_values": series.nunique(dropna=True),
            "mean": valid.mean() if len(valid) else np.nan,
            "std": valid.std() if len(valid) else np.nan,
            "min": valid.min() if len(valid) else np.nan,
            "median": valid.median() if len(valid) else np.nan,
            "max": valid.max() if len(valid) else np.nan,
        }
        column_records.append(record)

    # Label distribution (codes retained as observed)
    if "value" in df.columns:
        labels = df["value"].value_counts(dropna=False)

        for label, count in labels.items():
            label_records.append({
                "node": node,
                "label": str(label),
                "count": int(count),
                "percentage": count / len(df) * 100
            })

    # Store timestamp and selected measurements for gap-aware analysis
    selected = [
        c for c in df.columns
        if c == timestamp_col
        or c.lower() == "value"
        or sensor_category(c) in ("power", "temperature", "fan")
    ]

    temp = df[selected].copy()
    temp["node"] = node
    temp = temp.rename(columns={timestamp_col: "timestamp"})
    node_frames.append(temp)

# Save detailed inventory
inventory = pd.DataFrame(column_records)
inventory.to_csv(OUT_DIR / "sensor_column_inventory.csv", index=False)

labels = pd.DataFrame(label_records)
labels.to_csv(OUT_DIR / "label_distribution.csv", index=False)

# Summarize columns present across nodes
summary = (
    inventory.groupby(["column", "category"])
    .agg(
        nodes_present=("node", "nunique"),
        mean_missing_pct=("missing_pct", "mean"),
        worst_missing_pct=("missing_pct", "max"),
        mean_value=("mean", "mean"),
        minimum_value=("min", "min"),
        maximum_value=("max", "max")
    )
    .reset_index()
    .sort_values(["category", "nodes_present", "mean_missing_pct"],
                 ascending=[True, False, True])
)

summary.to_csv(OUT_DIR / "sensor_availability_summary.csv", index=False)

# Inspect label transitions without assuming what codes mean
transition_records = []

for df in node_frames:
    if "value" not in df.columns:
        continue

    df = df.sort_values("timestamp").copy()
    df["value"] = df["value"].astype("string")

    # Count consecutive observed label changes.
    observed = df.dropna(subset=["timestamp", "value"]).copy()
    observed["previous_label"] = observed["value"].shift(1)

    changes = observed[
        observed["value"] != observed["previous_label"]
    ]

    for _, row in changes.iterrows():
        transition_records.append({
            "node": row["node"],
            "timestamp": row["timestamp"],
            "previous_label": row["previous_label"],
            "current_label": row["value"]
        })

transitions = pd.DataFrame(transition_records)
transitions.to_csv(OUT_DIR / "label_transitions.csv", index=False)

print("\nSENSOR CATEGORY SUMMARY")
print(
    inventory.groupby("category")
    .agg(
        columns=("column", "nunique"),
        nodes=("node", "nunique"),
        average_missing_pct=("missing_pct", "mean")
    )
    .to_string()
)

print("\nMOST WIDELY AVAILABLE POWER, TEMPERATURE AND FAN COLUMNS")
print(
    summary[
        summary["category"].isin(["power", "temperature", "fan"])
    ].sort_values(
        ["nodes_present", "mean_missing_pct"],
        ascending=[False, True]
    ).head(35).to_string(index=False)
)

print("\nLABEL TRANSITION COUNTS")
if not transitions.empty:
    print(
        transitions.groupby(
            ["node", "previous_label", "current_label"],
            dropna=False
        ).size().to_string()
    )
else:
    print("No observed label transitions.")

print(f"\nReports saved to: {OUT_DIR}")
