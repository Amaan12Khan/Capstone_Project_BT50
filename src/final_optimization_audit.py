
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "reports" / "resource_optimization_v1_validation"
OUTPUT_DIR = ROOT / "reports" / "final_optimization_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_FILE = INPUT_DIR / "optimization_validation_job_results.csv"
PREDICTIONS_FILE = INPUT_DIR / "heldout_power_predictions.csv"
CATALOGUE_FILE = INPUT_DIR / "validation_training_catalogue.csv"

print("=" * 65)
print("FINAL PM100 RESOURCE OPTIMIZATION AUDIT")
print("=" * 65)

# ---------------------------------------------------------
# 1. Load existing validation results
# ---------------------------------------------------------

results = pd.read_csv(RESULTS_FILE)
predictions = pd.read_csv(PREDICTIONS_FILE)
catalogue = pd.read_csv(CATALOGUE_FILE)

print("\nLoaded files successfully.")
print("Optimization results:", results.shape)
print("Held-out predictions:", predictions.shape)
print("Training catalogue:", catalogue.shape)

# ---------------------------------------------------------
# 2. Validate required columns
# ---------------------------------------------------------

required = [
    "job_id",
    "actual_power_w",
    "baseline_predicted_power_w",
    "selected_predicted_power_w",
    "predicted_power_change_w",
    "optimization_status",
    "baseline_num_nodes_alloc",
    "selected_num_nodes_alloc",
    "baseline_num_cores_alloc",
    "selected_num_cores_alloc",
    "baseline_num_gpus_alloc",
    "selected_num_gpus_alloc",
    "baseline_mem_alloc",
    "selected_mem_alloc",
    "baseline_thermal_proxy_kw",
    "selected_thermal_proxy_kw",
]

missing = [c for c in required if c not in results.columns]

if missing:
    raise ValueError(f"Missing columns in results: {missing}")

# ---------------------------------------------------------
# 3. Join selected configurations to training catalogue
# ---------------------------------------------------------

config_cols = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
]

catalogue = catalogue.copy()

catalogue["num_nodes_alloc"] = catalogue["num_nodes_alloc"].astype(float)
catalogue["num_cores_alloc"] = catalogue["num_cores_alloc"].astype(float)
catalogue["num_gpus_alloc"] = catalogue["num_gpus_alloc"].astype(float)
catalogue["mem_alloc"] = catalogue["mem_alloc"].astype(float)

selected_keys = [
    "selected_num_nodes_alloc",
    "selected_num_cores_alloc",
    "selected_num_gpus_alloc",
    "selected_mem_alloc",
]

catalogue_lookup = catalogue.rename(columns={
    "num_nodes_alloc": "selected_num_nodes_alloc",
    "num_cores_alloc": "selected_num_cores_alloc",
    "num_gpus_alloc": "selected_num_gpus_alloc",
    "mem_alloc": "selected_mem_alloc",
    "training_job_count": "selected_configuration_training_count",
})

results = results.merge(
    catalogue_lookup[
        selected_keys + ["selected_configuration_training_count"]
    ],
    on=selected_keys,
    how="left"
)

# ---------------------------------------------------------
# 4. Resource allocation changes
# ---------------------------------------------------------

resource_pairs = {
    "nodes": (
        "baseline_num_nodes_alloc",
        "selected_num_nodes_alloc",
    ),
    "cores": (
        "baseline_num_cores_alloc",
        "selected_num_cores_alloc",
    ),
    "gpus": (
        "baseline_num_gpus_alloc",
        "selected_num_gpus_alloc",
    ),
    "memory": (
        "baseline_mem_alloc",
        "selected_mem_alloc",
    ),
}

for name, (baseline, selected) in resource_pairs.items():
    results[f"{name}_increased"] = (
        results[selected] > results[baseline]
    )
    results[f"{name}_decreased"] = (
        results[selected] < results[baseline]
    )
    results[f"{name}_unchanged"] = (
        results[selected] == results[baseline]
    )

results["all_resources_non_decreasing"] = True

for baseline, selected in resource_pairs.values():
    results["all_resources_non_decreasing"] &= (
        results[selected] >= results[baseline]
    )

results["selected_configuration_found_in_catalogue"] = (
    results["selected_configuration_training_count"].notna()
)

# ---------------------------------------------------------
# 5. Power prediction evaluation
# ---------------------------------------------------------

predictions["prediction_error_w"] = (
    predictions["predicted_power_w"]
    - predictions["actual_power_w"]
)

predictions["absolute_error_w"] = (
    predictions["prediction_error_w"].abs()
)

actual = predictions["actual_power_w"]
predicted = predictions["predicted_power_w"]

mae = predictions["absolute_error_w"].mean()
rmse = np.sqrt(
    np.mean((predicted - actual) ** 2)
)

if len(predictions) > 1 and actual.nunique() > 1:
    r2 = 1 - (
        np.sum((actual - predicted) ** 2)
        / np.sum((actual - actual.mean()) ** 2)
    )
else:
    r2 = np.nan

prediction_metrics = pd.DataFrame([{
    "heldout_jobs": len(predictions),
    "MAE_W": mae,
    "RMSE_W": rmse,
    "R2": r2,
    "mean_actual_power_W": actual.mean(),
    "mean_predicted_power_W": predicted.mean(),
    "mean_prediction_error_W": (
        predicted - actual
    ).mean(),
}])

# ---------------------------------------------------------
# 6. Optimization status and allocation summary
# ---------------------------------------------------------

status_summary = (
    results["optimization_status"]
    .value_counts(dropna=False)
    .rename_axis("optimization_status")
    .reset_index(name="job_count")
)

resource_summary = []

for name in resource_pairs:
    resource_summary.append({
        "resource": name,
        "increased_jobs": int(results[f"{name}_increased"].sum()),
        "decreased_jobs": int(results[f"{name}_decreased"].sum()),
        "unchanged_jobs": int(results[f"{name}_unchanged"].sum()),
    })

resource_summary = pd.DataFrame(resource_summary)

# ---------------------------------------------------------
# 7. Predicted power and thermal proxy audit
# ---------------------------------------------------------

results["recalculated_selected_thermal_kw"] = (
    results["selected_predicted_power_w"] / 1000
)

results["thermal_proxy_difference_kw"] = (
    results["selected_thermal_proxy_kw"]
    - results["recalculated_selected_thermal_kw"]
)

results["thermal_proxy_consistent"] = np.isclose(
    results["selected_thermal_proxy_kw"],
    results["recalculated_selected_thermal_kw"],
    atol=0.001,
    equal_nan=False
)

# ---------------------------------------------------------
# 8. Overall audit summary
# ---------------------------------------------------------

summary = pd.DataFrame([{
    "heldout_jobs": len(results),
    "jobs_with_selected_alternative": int(
        results["optimization_status"]
        .eq("alternative_configuration_selected").sum()
    ),
    "jobs_retaining_historical_allocation": int(
        results["optimization_status"]
        .eq("historical_allocation_retained").sum()
    ),
    "jobs_with_unsupported_baseline": int(
        results["optimization_status"]
        .eq("unsupported_baseline_configuration").sum()
    ),
    "selected_configs_found_in_catalogue": int(
        results["selected_configuration_found_in_catalogue"].sum()
    ),
    "selected_configs_missing_from_catalogue": int(
        (~results["selected_configuration_found_in_catalogue"]).sum()
    ),
    "all_resources_non_decreasing_jobs": int(
        results["all_resources_non_decreasing"].sum()
    ),
    "jobs_with_any_resource_decrease": int(
        (~results["all_resources_non_decreasing"]).sum()
    ),
    "mean_predicted_power_change_W": (
        results["predicted_power_change_w"].mean()
    ),
    "median_predicted_power_change_W": (
        results["predicted_power_change_w"].median()
    ),
    "mean_predicted_power_change_pct": (
        results["predicted_power_change_pct"].mean()
    ),
    "median_predicted_power_change_pct": (
        results["predicted_power_change_pct"].median()
    ),
    "thermal_proxy_consistent_jobs": int(
        results["thermal_proxy_consistent"].sum()
    ),
    "actual_counterfactual_power_available": False,
    "actual_counterfactual_runtime_available": False,
    "measured_energy_savings_available": False,
    "measured_cooling_savings_available": False,
}])

# ---------------------------------------------------------
# 9. Save audit outputs
# ---------------------------------------------------------

summary.to_csv(
    OUTPUT_DIR / "final_audit_summary.csv",
    index=False
)

prediction_metrics.to_csv(
    OUTPUT_DIR / "heldout_prediction_metrics.csv",
    index=False
)

status_summary.to_csv(
    OUTPUT_DIR / "optimization_status_audit.csv",
    index=False
)

resource_summary.to_csv(
    OUTPUT_DIR / "resource_allocation_audit.csv",
    index=False
)

results.to_csv(
    OUTPUT_DIR / "audited_job_results.csv",
    index=False
)

# ---------------------------------------------------------
# 10. Print report
# ---------------------------------------------------------

print("\nHELD-OUT POWER MODEL PERFORMANCE")
print(prediction_metrics.to_string(index=False))

print("\nOPTIMIZATION STATUS")
print(status_summary.to_string(index=False))

print("\nRESOURCE ALLOCATION CHANGES")
print(resource_summary.to_string(index=False))

print("\nFINAL AUDIT SUMMARY")
print(summary.to_string(index=False))

print("\nFiles saved in:")
print(OUTPUT_DIR)

print("\nAudit completed.")
