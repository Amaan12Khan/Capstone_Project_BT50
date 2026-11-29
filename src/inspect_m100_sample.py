
from pathlib import Path
import pyarrow.parquet as pq
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "m100_sample"

print("=" * 70)
print("M100 EXADATA SAMPLE DATA INSPECTION")
print("=" * 70)

files = sorted(DATA_DIR.rglob("*.parquet"))

print(f"\nTotal Parquet files: {len(files)}")

for file in files:

    print("\n" + "=" * 70)
    print("FILE:", file.relative_to(DATA_DIR))

    try:
        parquet_file = pq.ParquetFile(file)

        print("Rows:", parquet_file.metadata.num_rows)
        print("Row groups:", parquet_file.metadata.num_row_groups)
        print("Columns:", parquet_file.schema.names)

        table = parquet_file.read()
        df = table.to_pandas()

        print("\nDATA TYPES:")
        print(df.dtypes.to_string())

        print("\nSAMPLE RECORDS:")
        print(df.head(3).to_string())

        print("\nMISSING VALUES:")
        print(df.isna().sum().to_string())

    except Exception as e:
        print("ERROR:", str(e))

print("\nInspection completed.")
