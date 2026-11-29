
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "m100_sample" / "rack_0"
OUT_DIR = ROOT / "reports" / "m100_power_temporal_v1"

OUT_DIR.mkdir(parents=True, exist_ok=True)

POWER = "total_power_avg"

SENSORS = [
    "ambient_avg",
    "gpu0_core_temp_avg",
    "gpu1_core_temp_avg",
    "gpu3_core_temp_avg",
    "fan0_0_avg",
    "fan1_0_avg",
    "fan2_0_avg",
    "fan3_0_avg",
]

LAGS = {
    "15_min": 1,
    "30_min": 2,
    "60_min": 4,
    "120_min": 8,
}

EXPECTED_INTERVAL = pd.Timedelta(minutes=15)


def safe_corr(a, b, method="pearson"):
    valid = pd.concat(
        [a.rename("a"), b.rename("b")], axis=1
    ).dropna()

    if len(valid) < 100:
        return np.nan

    if valid["a"].nunique() < 2 or valid["b"].nunique() < 2:
        return np.nan

    return valid["a"].corr(valid["b"], method=method)


def calculate_autocorrelation(df, lag):
    """Calculate lag correlation without crossing time gaps."""
    actual = []
    previous = []

    for _, segment in df.groupby("segment"):
        values = segment[POWER].reset_index(drop=True)

        if len(values) <= lag:
            continue

        actual.extend(values.iloc[lag:].tolist())
        previous.extend(values.iloc[:-lag].tolist())

    if len(actual) < 100:
        return np.nan

    return pd.Series(actual).corr(pd.Series(previous))


def analyze_node(file):
    node = file.stem
    print(f"Analysing node {node}")

    columns = ["timestamp", POWER] + SENSORS

    df = pd.read_parquet(file, columns=columns)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce", utc=True
    )

    for col in [POWER] + SENSORS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = (
        df.dropna(subset=["timestamp"])
        .sort_values("timestamp")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )

    # Each segment contains consecutive 15-minute observations.
    time_gap = df["timestamp"].diff()
    df["segment"] = (
        time_gap.ne(EXPECTED_INTERVAL)
    ).cumsum()

    power = df[POWER].dropna()

    if len(power) < 100:
        return None, None, None

    # Basic power distribution and variability
    power_mean = power.mean()
    power_std = power.std()
    power_median = power.median()

    power_stats = {
        "node": node,
        "total_rows": len(df),
        "valid_power_rows": len(power),
        "power_missing_pct": df[POWER].isna().mean() * 100,
        "power_mean": power_mean,
        "power_std": power_std,
        "power_median": power_median,
        "power_min": power.min(),
        "power_max": power.max(),
        "power_p05": power.quantile(0.05),
        "power_p25": power.quantile(0.25),
        "power_p75": power.quantile(0.75),
        "power_p95": power.quantile(0.95),
        "power_cv_pct": (
            power_std / abs(power_mean) * 100
            if power_mean != 0 else np.nan
        ),
        "power_iqr": (
            power.quantile(0.75) - power.quantile(0.25)
        ),
    }

    # Consecutive changes, calculated only inside continuous segments.
    consecutive_changes = []

    for _, segment in df.groupby("segment"):
        values = segment[POWER].dropna()

        if len(values) < 2:
            continue

        differences = values.diff().dropna()
        consecutive_changes.extend(differences.tolist())

    changes = pd.Series(consecutive_changes, dtype=float)

    if len(changes):
        abs_changes = changes.abs()

        power_stats.update({
            "mean_absolute_change": abs_changes.mean(),
            "median_absolute_change": abs_changes.median(),
            "p95_absolute_change": abs_changes.quantile(0.95),
            "p99_absolute_change": abs_changes.quantile(0.99),
            "max_absolute_change": abs_changes.max(),
            "positive_change_pct": (changes > 0).mean() * 100,
            "negative_change_pct": (changes < 0).mean() * 100,
        })

        # A large change is defined here as greater than
        # three times the node's median absolute change.
        threshold = 3 * abs_changes.median()

        power_stats["large_change_threshold"] = threshold
        power_stats["large_change_count"] = int(
            (abs_changes > threshold).sum()
        )
        power_stats["large_change_pct"] = (
            (abs_changes > threshold).mean() * 100
        )
    else:
        power_stats.update({
            "mean_absolute_change": np.nan,
            "median_absolute_change": np.nan,
            "p95_absolute_change": np.nan,
            "p99_absolute_change": np.nan,
            "max_absolute_change": np.nan,
            "positive_change_pct": np.nan,
            "negative_change_pct": np.nan,
            "large_change_threshold": np.nan,
            "large_change_count": 0,
            "large_change_pct": np.nan,
        })

    # Autocorrelation
    autocorrelation = {"node": node}

    for name, lag in LAGS.items():
        autocorrelation[name] = calculate_autocorrelation(df, lag)

    # Correlations with sensor measurements.
    correlations = []

    for sensor in SENSORS:
        correlations.append({
            "node": node,
            "sensor": sensor,
            "valid_pairs": int(
                df[[POWER, sensor]].dropna().shape[0]
            ),
            "pearson_power_corr": safe_corr(
                df[POWER], df[sensor], "pearson"
            ),
            "spearman_power_corr": safe_corr(
                df[POWER], df[sensor], "spearman"
            ),
        })

    # Relationship between power changes and sensor changes.
    for sensor in SENSORS:
        valid_segments = []

        for _, segment in df.groupby("segment"):
            temp = segment[[POWER, sensor]].copy()
            temp["power_change"] = temp[POWER].diff()
            temp["sensor_change"] = temp[sensor].diff()
            valid_segments.append(temp)

        if valid_segments:
            combined = pd.concat(
                valid_segments, ignore_index=True
            )

            correlations.append({
                "node": node,
                "sensor": sensor + "_change",
                "valid_pairs": int(
                    combined[
                        ["power_change", "sensor_change"]
                    ].dropna().shape[0]
                ),
                "pearson_power_corr": safe_corr(
                    combined["power_change"],
                    combined["sensor_change"],
                    "pearson"
                ),
                "spearman_power_corr": safe_corr(
                    combined["power_change"],
                    combined["sensor_change"],
                    "spearman"
                ),
            })

    return (
        power_stats,
        autocorrelation,
        correlations
    )


files = sorted(DATA_DIR.glob("*.parquet"))

if not files:
    raise FileNotFoundError(
        f"No Parquet files found in {DATA_DIR}"
    )

power_results = []
autocorrelation_results = []
correlation_results = []

for file in files:
    result = analyze_node(file)

    if result[0] is None:
        print(f"Skipping {file.name}")
        continue

    power_stats, autocorrelation, correlations = result

    power_results.append(power_stats)
    autocorrelation_results.append(autocorrelation)
    correlation_results.extend(correlations)


power_df = pd.DataFrame(power_results)
autocorr_df = pd.DataFrame(autocorrelation_results)
corr_df = pd.DataFrame(correlation_results)

power_df.to_csv(
    OUT_DIR / "node_power_statistics.csv",
    index=False
)

autocorr_df.to_csv(
    OUT_DIR / "node_power_autocorrelation.csv",
    index=False
)

corr_df.to_csv(
    OUT_DIR / "node_sensor_correlations.csv",
    index=False
)


# Overall sensor correlations, macro-averaged by node.
sensor_summary = (
    corr_df.groupby("sensor")
    .agg(
        nodes=("node", "nunique"),
        mean_pearson=("pearson_power_corr", "mean"),
        mean_spearman=("spearman_power_corr", "mean"),
        median_pearson=("pearson_power_corr", "median"),
        median_spearman=("spearman_power_corr", "median"),
    )
    .reset_index()
)

sensor_summary.to_csv(
    OUT_DIR / "sensor_correlation_summary.csv",
    index=False
)


print("\nPOWER VARIABILITY BY NODE")
print(
    power_df[
        [
            "node",
            "power_mean",
            "power_std",
            "power_cv_pct",
            "mean_absolute_change",
            "p95_absolute_change",
            "large_change_pct",
        ]
    ].round(4).to_string(index=False)
)

print("\nPOWER AUTOCORRELATION")
print(autocorr_df.round(4).to_string(index=False))

print("\nSENSOR CORRELATION SUMMARY")
print(sensor_summary.round(4).to_string(index=False))

print(f"\nReports saved to: {OUT_DIR}")
