
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "m100_sample" / "rack_0"
OUT_DIR = ROOT / "reports" / "m100_forecasting_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

# These are diagnostic checks, not automatic cleaning rules.
SUSPICIOUS_CHECKS = {
    "total_power_avg": lambda s: s < 0,
    "ambient_avg": lambda s: (s < -20) | (s > 60),
    "gpu0_core_temp_avg": lambda s: (s < -20) | (s > 120),
    "gpu1_core_temp_avg": lambda s: (s < -20) | (s > 120),
    "gpu3_core_temp_avg": lambda s: (s < -20) | (s > 120),
    "fan0_0_avg": lambda s: s < 0,
    "fan1_0_avg": lambda s: s < 0,
    "fan2_0_avg": lambda s: s < 0,
    "fan3_0_avg": lambda s: s < 0,
}

files = sorted(DATA_DIR.glob("*.parquet"))

if not files:
    raise FileNotFoundError(f"No Parquet files in {DATA_DIR}")

sensor_rows = []
node_rows = []

for file in files:
    print(f"Auditing {file.name}")

    df = pd.read_parquet(file)

    if "timestamp" not in df.columns:
        raise ValueError(
            f"timestamp column missing in {file.name}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce", utc=True
    )

    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")

    times = df["timestamp"].drop_duplicates().sort_values()
    intervals = times.diff().dropna()

    node_rows.append({
        "node": file.stem,
        "rows": len(df),
        "start": times.min(),
        "end": times.max(),
        "intervals_15min_pct": (
            (intervals == pd.Timedelta(minutes=15)).mean() * 100
            if len(intervals) else np.nan
        ),
        "gaps_over_15min": int(
            (intervals > pd.Timedelta(minutes=15)).sum()
        ),
        "largest_gap_hours": (
            intervals.max().total_seconds() / 3600
            if len(intervals) else np.nan
        )
    })

    for col in SENSORS:
        if col not in df.columns:
            sensor_rows.append({
                "node": file.stem,
                "sensor": col,
                "present": False
            })
            continue

        values = pd.to_numeric(df[col], errors="coerce")
        valid = values.dropna()

        suspicious = SUSPICIOUS_CHECKS.get(col)
        suspicious_count = (
            int(suspicious(valid).sum())
            if suspicious else 0
        )

        sensor_rows.append({
            "node": file.stem,
            "sensor": col,
            "present": True,
            "rows": len(df),
            "valid_count": len(valid),
            "missing_pct": values.isna().mean() * 100,
            "zero_count": int((valid == 0).sum()),
            "suspicious_count": suspicious_count,
            "mean": valid.mean() if len(valid) else np.nan,
            "std": valid.std() if len(valid) else np.nan,
            "min": valid.min() if len(valid) else np.nan,
            "median": valid.median() if len(valid) else np.nan,
            "max": valid.max() if len(valid) else np.nan
        })

sensor_df = pd.DataFrame(sensor_rows)
node_df = pd.DataFrame(node_rows)

sensor_df.to_csv(
    OUT_DIR / "sensor_quality_by_node.csv", index=False
)
node_df.to_csv(
    OUT_DIR / "node_time_quality.csv", index=False
)

print("\nSENSOR QUALITY SUMMARY")
print(
    sensor_df.groupby("sensor", dropna=False)
    .agg(
        nodes_present=("present", "sum"),
        average_missing_pct=("missing_pct", "mean"),
        total_zeros=("zero_count", "sum"),
        total_suspicious=("suspicious_count", "sum"),
        overall_min=("min", "min"),
        overall_median=("median", "median"),
        overall_max=("max", "max")
    )
    .to_string()
)

print("\nNODE TIME QUALITY")
print(node_df.to_string(index=False))

print(f"\nReports saved to: {OUT_DIR}")
