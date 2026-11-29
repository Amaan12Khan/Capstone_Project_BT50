
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "reports" / "m100_rolling_window_optimization_v2"
OUTPUT_DIR = ROOT / "reports" / "m100_node_robustness_v1"

PREDICTIONS_FILE = INPUT_DIR / "all_predictions.csv"
SELECTION_FILE = INPUT_DIR / "selected_methods.csv"

HORIZONS = ["15min", "30min", "60min"]

PERIOD_ORDER = ["train", "validation", "test"]

PERSISTENCE = "Persistence"

# =========================================================
# HELPERS
# =========================================================

def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
        "samples": len(actual),
    }


def top_error_contribution(actual, predicted):
    """
    Fraction of total squared error contributed by the
    largest 1% of absolute prediction errors.
    """
    errors = np.abs(
        np.asarray(actual, dtype=float)
        - np.asarray(predicted, dtype=float)
    )

    if len(errors) == 0:
        return np.nan

    squared = errors ** 2
    total = squared.sum()

    if total == 0:
        return 0.0

    count = max(1, int(np.ceil(len(errors) * 0.01)))
    largest = np.sort(squared)[-count:]

    return largest.sum() / total


def load_inputs():
    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(PREDICTIONS_FILE)

    if not SELECTION_FILE.exists():
        raise FileNotFoundError(SELECTION_FILE)

    predictions = pd.read_csv(PREDICTIONS_FILE)
    selections = pd.read_csv(SELECTION_FILE)

    required = [
        "node_id",
        "segment_id",
        "input_timestamp",
        "target_timestamp",
        "horizon",
        "period",
        "actual",
        "Persistence",
    ]

    missing = [c for c in required if c not in predictions.columns]

    if missing:
        raise ValueError(
            f"Missing columns in predictions file: {missing}"
        )

    predictions["input_timestamp"] = pd.to_datetime(
        predictions["input_timestamp"], utc=True
    )

    predictions["target_timestamp"] = pd.to_datetime(
        predictions["target_timestamp"], utc=True
    )

    numeric_columns = [
        c for c in predictions.columns
        if c == "actual"
        or c == "Persistence"
        or c.startswith("Rolling_Mean_")
    ]

    for col in numeric_columns:
        predictions[col] = pd.to_numeric(
            predictions[col], errors="coerce"
        )

    predictions = predictions.dropna(
        subset=["actual", "Persistence"]
    )

    predictions["node_id"] = predictions["node_id"].astype(str)

    return predictions, selections


# =========================================================
# SELECTED METHOD COMPARISON
# =========================================================

def selected_method_map(selections):
    result = {}

    for _, row in selections.iterrows():
        result[str(row["horizon"])] = str(
            row["selected_method"]
        )

    return result


def calculate_node_period_metrics(predictions, selection_map):
    rows = []

    for (node, period, horizon), group in predictions.groupby(
        ["node_id", "period", "horizon"]
    ):
        if horizon not in selection_map:
            continue

        selected = selection_map[horizon]

        if selected not in group.columns:
            continue

        for method in [PERSISTENCE, selected]:
            metrics = calculate_metrics(
                group["actual"],
                group[method],
            )

            rows.append({
                "node_id": node,
                "period": period,
                "horizon": horizon,
                "method": method,
                **metrics,
                "top_1pct_squared_error_share":
                    top_error_contribution(
                        group["actual"],
                        group[method],
                    ),
            })

    return pd.DataFrame(rows)


def calculate_node_test_comparison(node_metrics):
    test = node_metrics[
        node_metrics["period"] == "test"
    ].copy()

    rows = []

    for (node, horizon), group in test.groupby(
        ["node_id", "horizon"]
    ):
        persistence = group[
            group["method"] == PERSISTENCE
        ]

        rolling = group[
            group["method"] != PERSISTENCE
        ]

        if persistence.empty or rolling.empty:
            continue

        p = persistence.iloc[0]
        r = rolling.iloc[0]

        rows.append({
            "node_id": node,
            "horizon": horizon,
            "selected_rolling_method": r["method"],
            "persistence_MAE": p["MAE"],
            "rolling_MAE": r["MAE"],
            "MAE_difference_rolling_minus_persistence":
                r["MAE"] - p["MAE"],
            "persistence_RMSE": p["RMSE"],
            "rolling_RMSE": r["RMSE"],
            "RMSE_difference_rolling_minus_persistence":
                r["RMSE"] - p["RMSE"],
            "persistence_R2": p["R2"],
            "rolling_R2": r["R2"],
            "rolling_wins_MAE": r["MAE"] < p["MAE"],
            "rolling_wins_RMSE": r["RMSE"] < p["RMSE"],
            "rolling_wins_R2": r["R2"] > p["R2"],
        })

    return pd.DataFrame(rows)


# =========================================================
# POWER VARIABILITY BY PERIOD
# =========================================================

def calculate_power_variability(predictions):
    """
    Use actual target values once per target timestamp and
    segment. Consecutive changes are calculated only when
    timestamps are exactly 15 minutes apart.
    """

    unique_data = predictions[
        [
            "node_id",
            "segment_id",
            "target_timestamp",
            "period",
            "actual",
        ]
    ].drop_duplicates(
        subset=[
            "node_id",
            "segment_id",
            "target_timestamp",
        ]
    )

    rows = []

    for (node, period), group in unique_data.groupby(
        ["node_id", "period"]
    ):
        group = group.sort_values("target_timestamp").copy()

        values = group["actual"].dropna()

        if len(values) < 2:
            continue

        mean_value = values.mean()
        std_value = values.std()
        cv = (
            std_value / abs(mean_value) * 100
            if mean_value != 0 else np.nan
        )

        group["time_diff"] = (
            group.groupby("segment_id")["target_timestamp"]
            .diff()
        )

        group["power_change"] = (
            group.groupby("segment_id")["actual"]
            .diff()
        )

        consecutive = group[
            group["time_diff"] == pd.Timedelta(minutes=15)
        ]["power_change"].dropna()

        rows.append({
            "node_id": node,
            "period": period,
            "observations": len(values),
            "power_mean": mean_value,
            "power_std": std_value,
            "power_CV_percent": cv,
            "mean_absolute_consecutive_change":
                consecutive.abs().mean(),
            "median_absolute_consecutive_change":
                consecutive.abs().median(),
            "p95_absolute_consecutive_change":
                consecutive.abs().quantile(0.95),
            "consecutive_pairs": len(consecutive),
        })

    return pd.DataFrame(rows)


# =========================================================
# ERROR DISTRIBUTION ANALYSIS
# =========================================================

def calculate_error_distribution(predictions, selection_map):
    rows = []

    for horizon in HORIZONS:
        selected = selection_map.get(horizon)

        if selected is None:
            continue

        subset = predictions[
            (predictions["horizon"] == horizon)
            & (predictions["period"] == "test")
        ].copy()

        for method in [PERSISTENCE, selected]:
            errors = (
                subset["actual"] - subset[method]
            ).abs()

            rows.append({
                "horizon": horizon,
                "method": method,
                "mean_absolute_error": errors.mean(),
                "median_absolute_error": errors.median(),
                "p90_absolute_error": errors.quantile(0.90),
                "p95_absolute_error": errors.quantile(0.95),
                "p99_absolute_error": errors.quantile(0.99),
                "maximum_absolute_error": errors.max(),
                "top_1pct_squared_error_share":
                    top_error_contribution(
                        subset["actual"],
                        subset[method],
                    ),
            })

    return pd.DataFrame(rows)


# =========================================================
# PERIOD PERFORMANCE SUMMARY
# =========================================================

def calculate_period_summary(node_metrics):
    rows = []

    for (period, horizon, method), group in node_metrics.groupby(
        ["period", "horizon", "method"]
    ):
        rows.append({
            "period": period,
            "horizon": horizon,
            "method": method,
            "mean_node_MAE": group["MAE"].mean(),
            "mean_node_RMSE": group["RMSE"].mean(),
            "mean_node_R2": group["R2"].mean(),
            "nodes": group["node_id"].nunique(),
        })

    result = pd.DataFrame(rows)

    result["period"] = pd.Categorical(
        result["period"],
        categories=PERIOD_ORDER,
        ordered=True,
    )

    return result.sort_values(
        ["horizon", "period", "method"]
    )


# =========================================================
# MAIN
# =========================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("M100 NODE-LEVEL ROBUSTNESS AND ERROR ANALYSIS V1")
    print("=" * 70)

    predictions, selections = load_inputs()

    selection_map = selected_method_map(selections)

    print(f"Prediction rows: {len(predictions):,}")
    print(f"Nodes: {predictions['node_id'].nunique()}")
    print(f"Horizons: {sorted(predictions['horizon'].unique())}")
    print(f"Selected methods: {selection_map}")

    # 1. Per-node metrics for all periods
    node_metrics = calculate_node_period_metrics(
        predictions,
        selection_map,
    )

    # 2. Per-node final test comparison
    test_comparison = calculate_node_test_comparison(
        node_metrics
    )

    # 3. Power variability across periods
    variability = calculate_power_variability(
        predictions
    )

    # 4. Error distribution
    error_distribution = calculate_error_distribution(
        predictions,
        selection_map,
    )

    # 5. Equal-weight node summary across periods
    period_summary = calculate_period_summary(
        node_metrics
    )

    # 6. Win counts
    win_rows = []

    for horizon, group in test_comparison.groupby("horizon"):
        win_rows.append({
            "horizon": horizon,
            "nodes_evaluated": group["node_id"].nunique(),
            "rolling_wins_MAE": int(
                group["rolling_wins_MAE"].sum()
            ),
            "rolling_wins_RMSE": int(
                group["rolling_wins_RMSE"].sum()
            ),
            "rolling_wins_R2": int(
                group["rolling_wins_R2"].sum()
            ),
        })

    win_summary = pd.DataFrame(win_rows)

    # Save all outputs
    outputs = {
        "node_period_metrics.csv": node_metrics,
        "node_test_comparison.csv": test_comparison,
        "power_variability_by_period.csv": variability,
        "test_error_distribution.csv": error_distribution,
        "period_performance_summary.csv": period_summary,
        "node_win_summary.csv": win_summary,
    }

    for filename, dataframe in outputs.items():
        dataframe.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

    # -----------------------------------------------------
    # PRINT RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("NODE WIN SUMMARY ON FINAL TEST")
    print("=" * 70)

    print(
        win_summary.to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("POWER VARIABILITY BY PERIOD")
    print("=" * 70)

    print(
        variability.groupby("period")[
            [
                "power_mean",
                "power_std",
                "power_CV_percent",
                "mean_absolute_consecutive_change",
                "p95_absolute_consecutive_change",
            ]
        ].mean().to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n" + "=" * 70)
    print("TEST ERROR DISTRIBUTION")
    print("=" * 70)

    print(
        error_distribution.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n" + "=" * 70)
    print("NODE-LEVEL TEST COMPARISON")
    print("=" * 70)

    print(
        test_comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n" + "=" * 70)
    print("PERIOD PERFORMANCE SUMMARY")
    print("=" * 70)

    print(
        period_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print(f"Reports saved to: {OUTPUT_DIR}")

    for filename in outputs:
        print(f" - {filename}")


if __name__ == "__main__":
    main()
