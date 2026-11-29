
from pathlib import Path
import pandas as pd

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

files = [
    "100 FNvs (CPU utilization).csv",
    "100 FNvs (Memory usage).csv",
]

for filename in files:
    file_path = DATA_DIR / filename

    print("\n" + "=" * 60)
    print(f"DATASET: {filename}")
    print("=" * 60)

    if not file_path.exists():
        print(f"File not found: {file_path}")
        continue

    try:
        df = pd.read_csv(file_path)

        print("\nShape (rows, columns):", df.shape)
        print("\nColumn names:")
        print(df.columns.tolist())

        print("\nFirst 5 rows:")
        print(df.head())

        print("\nData types:")
        print(df.dtypes)

        print("\nMissing values:")
        print(df.isnull().sum())

        if "Node-ID" in df.columns:
            print("\nNumber of unique VMs:", df["Node-ID"].nunique())

        if "Timestamp" in df.columns:
            timestamps = pd.to_datetime(
                df["Timestamp"], errors="coerce"
            )
            print("\nFirst timestamp:", timestamps.min())
            print("Last timestamp:", timestamps.max())
            print("Invalid timestamps:", timestamps.isna().sum())

    except Exception as error:
        print(f"Error reading dataset: {error}")
