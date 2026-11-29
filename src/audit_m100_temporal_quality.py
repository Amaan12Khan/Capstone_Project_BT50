
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "m100_sample"
OUT_DIR = ROOT / "reports" / "m100_temporal_quality"

OUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted((DATA_DIR / "rack_0").glob("*.parquet"))

if not files:
    raise FileNotFoundError(
        f"No Parquet files found in {DATA_DIR / 'rack_0'}"
    )

time_rows = []
missing_rows = []
label_rows = []

for file in files:
    print("Checking:", file.name)

    df = pq.read_table(file).to_pandas()
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True, errors="coerce"
    )
    df = df.sort_values("timestamp")

    ts = df["timestamp"].dropna()
    gaps = ts.diff().dropna()

    time_rows.append({
        "node": file.stem,
        "rows": len(df),
        "start": ts.min(),
        "end": ts.max(),
        "duplicate_timestamps": int(ts.duplicated().sum()),
        "interval_15min_pct": (
            (gaps == pd.Timedelta(minutes=15)).mean() * 100
            if len(gaps) else None
        ),
        "interval_over_15min": int(
            (gaps > pd.Timedelta(minutes=15)).sum()
        ),
        "interval_under_15min": int(
            (gaps < pd.Timedelta(minutes=15)).sum()
        ),
        "largest_gap_hours": (
            gaps.max().total_seconds() / 3600
            if len(gaps) else None
        )
    })

    # Missingness for all sensor columns
    for col in df.columns:
        if col == "timestamp":
            continue

        missing_rows.append({
            "node": file.stem,
            "column": col,
            "missing_count": int(df[col].isna().sum()),
            "missing_pct": float(df[col].isna().mean() * 100)
        })

    if "value" in df.columns:
        counts = df["value"].value_counts(dropna=False)

        for label, count in counts.items():
            label_rows.append({
                "node": file.stem,
                "label": str(label),
                "count": int(count),
                "percentage": float(count / len(df) * 100)
            })

time_df = pd.DataFrame(time_rows)
missing_df = pd.DataFrame(missing_rows)
labels_df = pd.DataFrame(label_rows)

time_df.to_csv(OUT_DIR / "temporal_quality.csv", index=False)
missing_df.to_csv(OUT_DIR / "sensor_missingness.csv", index=False)
labels_df.to_csv(OUT_DIR / "label_distribution.csv", index=False)

# Summarise sensor missingness across rack files
sensor_summary = (
    missing_df.groupby("column")
    .agg(
        mean_missing_pct=("missing_pct", "mean"),
        max_missing_pct=("missing_pct", "max"),
        min_missing_pct=("missing_pct", "min"),
        nodes=("node", "nunique")
    )
    .sort_values("mean_missing_pct", ascending=False)
    .reset_index()
)

sensor_summary.to_csv(
    OUT_DIR / "sensor_missingness_summary.csv", index=False
)

print("\nTEMPORAL QUALITY")
print(time_df.to_string(index=False))

print("\nMOST COMPLETE SENSOR COLUMNS")
print(
    sensor_summary.sort_values("mean_missing_pct")
    .head(35).to_string(index=False)
)

print("\nLEAST COMPLETE SENSOR COLUMNS")
print(sensor_summary.head(20).to_string(index=False))

print("\nLABEL DISTRIBUTION")
print(labels_df.to_string(index=False))

print("\nReports saved to:", OUT_DIR)
