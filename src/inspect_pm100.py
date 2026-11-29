
from pathlib import Path
import pandas as pd

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "pm100"
    / "job_table.parquet"
)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Download job_table.parquet and place it in data/pm100/."
    )

print("Loading PM100 dataset...")
df = pd.read_parquet(DATA_PATH)

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nFirst 5 rows:")
print(df.head().to_string())

print("\nMissing values:")
print(df.isnull().sum().sort_values(ascending=False))

print("\nNumerical summary:")
print(df.describe().T.to_string())

print("\nMemory usage:")
print(f"{df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
