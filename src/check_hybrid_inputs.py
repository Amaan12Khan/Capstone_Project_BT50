
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

files = {
    "Workload-energy anomaly results":
        ROOT / "reports" / "pm100_energy_anomaly_results.csv",

    "Power anomaly results":
        ROOT / "reports" / "pm100_power_anomaly_results.csv",

    "Temporal validation":
        ROOT / "reports" / "temporal_validation_100"
        / "temporal_features_100_jobs.csv"
}

for name, path in files.items():

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        continue

    df = pd.read_csv(path, nrows=5)

    print("Columns:")
    print(df.columns.tolist())

    print("\nSample:")
    print(df.head(3).to_string(index=False))
