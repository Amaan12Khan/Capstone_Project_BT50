
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "m100_sensor_inventory"

inventory = pd.read_csv(
    REPORT_DIR / "sensor_column_inventory.csv"
)

targets = [
    "total_power_avg",
    "total_power_max",
    "ambient_avg",
    "fan0_0_avg",
    "fan1_0_avg",
    "fan2_0_avg",
    "fan3_0_avg",
    "fan0_1_avg",
    "fan1_1_avg",
    "fan2_1_avg",
    "fan3_1_avg",
]

# Add all average CPU/GPU temperature measurements
temperature_columns = inventory[
    inventory["column"].str.contains(
        "temp_avg", case=False, na=False
    )
]["column"].drop_duplicates().tolist()

targets.extend(temperature_columns)

summary = (
    inventory[inventory["column"].isin(targets)]
    .groupby(["column", "category"])
    .agg(
        nodes_present=("node", "nunique"),
        mean_missing_pct=("missing_pct", "mean"),
        worst_missing_pct=("missing_pct", "max"),
        mean_value=("mean", "mean"),
        minimum=("min", "min"),
        maximum=("max", "max")
    )
    .reset_index()
    .sort_values(
        ["category", "nodes_present", "mean_missing_pct"],
        ascending=[True, False, True]
    )
)

print("\nTARGET SENSOR AVAILABILITY")
print(summary.to_string(index=False))

summary.to_csv(
    REPORT_DIR / "target_sensor_availability.csv",
    index=False
)

print("\nSaved target_sensor_availability.csv")
