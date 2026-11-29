
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "m100_sample"
OUT_DIR = ROOT / "reports" / "m100_sample_audit"

OUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.rglob("*.parquet"))

summary = []
label_results = []
power_results = []

print("=" * 65)
print("M100 SAMPLE DATASET AUDIT")
print("=" * 65)

for file in files:
    print(f"\nInspecting: {file.name}")

    pf = pq.ParquetFile(file)
    df = pf.read().to_pandas()

    total_rows = len(df)

    row = {
        "file": file.name,
        "folder": file.parent.name,
        "rows": total_rows,
        "columns": len(df.columns),
        "start_time": df["timestamp"].min(),
        "end_time": df["timestamp"].max(),
        "duplicate_timestamps": int(
            df["timestamp"].duplicated().sum()
        )
    }

    for col in [
        "total_power_avg",
        "p0_power_avg",
        "p1_power_avg",
        "ambient_avg",
        "fan_disk_power_avg",
        "value"
    ]:
        if col in df.columns:
            row[f"{col}_missing_pct"] = (
                df[col].isna().mean() * 100
            )

    summary.append(row)

    # Anomaly-label distribution
    if "value" in df.columns:
        counts = df["value"].value_counts(
            dropna=False
        )

        for label, count in counts.items():
            label_results.append({
                "file": file.name,
                "label": str(label),
                "count": int(count),
                "percentage": float(
                    count / total_rows * 100
                )
            })

    # Power statistics
    for col in [
        "total_power_avg",
        "p0_power_avg",
        "p1_power_avg"
    ]:
        if col in df.columns:
            s = pd.to_numeric(
                df[col], errors="coerce"
            ).dropna()

            if len(s):
                power_results.append({
                    "file": file.name,
                    "column": col,
                    "valid_count": len(s),
                    "mean": s.mean(),
                    "std": s.std(),
                    "min": s.min(),
                    "median": s.median(),
                    "max": s.max()
                })

summary_df = pd.DataFrame(summary)
labels_df = pd.DataFrame(label_results)
power_df = pd.DataFrame(power_results)

summary_df.to_csv(
    OUT_DIR / "file_summary.csv", index=False
)
labels_df.to_csv(
    OUT_DIR / "anomaly_label_distribution.csv",
    index=False
)
power_df.to_csv(
    OUT_DIR / "power_statistics.csv", index=False
)

print("\n" + "=" * 65)
print("FILE SUMMARY")
print("=" * 65)
print(summary_df.to_string(index=False))

print("\nANOMALY LABEL DISTRIBUTION")
print(labels_df.to_string(index=False))

print("\nPOWER STATISTICS")
print(power_df.to_string(index=False))

print("\nReports saved to:", OUT_DIR)
