
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

PARQUET_FILE = ROOT / "data" / "pm100" / "job_table.parquet"

OUTPUT_DIR = ROOT / "reports" / "power_profile_plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

JOBS = {
    2991145: "Potential Power Anomaly",
    3973643: "Matched Normal"
}

power_data = {}

print("Extracting original power profiles...")

parquet = pq.ParquetFile(PARQUET_FILE)

for batch in parquet.iter_batches(
    batch_size=5000,
    columns=["job_id", "node_power_consumption"]
):
    ids = batch.column(0).to_pylist()
    arrays = batch.column(1).to_pylist()

    for job_id, values in zip(ids, arrays):
        if int(job_id) in JOBS and values:
            power_data[int(job_id)] = np.asarray(
                values, dtype=float
            )

    if len(power_data) == len(JOBS):
        break

if len(power_data) != len(JOBS):
    raise ValueError("Could not retrieve all selected jobs.")


# --------------------------------------------------
# INDIVIDUAL POWER PROFILES
# --------------------------------------------------

for job_id, values in power_data.items():

    label = JOBS[job_id]

    plt.figure(figsize=(12, 5))

    sample_numbers = np.arange(len(values))

    plt.plot(
        sample_numbers,
        values,
        linewidth=1
    )

    plt.axhline(
        np.median(values),
        linestyle="--",
        label="Median power"
    )

    plt.title(f"PM100 Power Profile - Job {job_id} ({label})")
    plt.xlabel("Sample number")
    plt.ylabel("Recorded aggregate power (W)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    filename = OUTPUT_DIR / f"job_{job_id}_profile.png"

    plt.savefig(filename, dpi=150)
    plt.close()

    print("Saved:", filename.name)


# --------------------------------------------------
# COMBINED COMPARISON
# --------------------------------------------------

plt.figure(figsize=(13, 6))

for job_id, values in power_data.items():

    plt.plot(
        np.arange(len(values)),
        values,
        label=f"{job_id} - {JOBS[job_id]}",
        linewidth=1
    )

plt.title("Power Profile Comparison")
plt.xlabel("Sample number")
plt.ylabel("Recorded aggregate power (W)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

combined_path = OUTPUT_DIR / "power_profile_comparison.png"

plt.savefig(combined_path, dpi=150)
plt.close()

print("\nSaved combined comparison:", combined_path.name)
print("\nPOWER PROFILE VISUALIZATION COMPLETE")
