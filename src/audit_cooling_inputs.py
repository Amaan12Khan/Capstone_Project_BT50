
from pathlib import Path
import pandas as pd

# Project directories
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports" / "cooling_input_audit"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

KEYWORDS = [
    "cool", "temperature", "thermal", "heat", "fan",
    "hvac", "chiller", "ambient", "airflow", "humidity",
    "power", "energy", "cpu", "memory", "node",
    "gpu", "utilization", "pue"
]

audit_rows = []
all_columns = []

print("=" * 65)
print("GREEN DATA CENTER - COOLING INPUT AUDIT")
print("=" * 65)

files = [
    p for p in DATA_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in [".csv", ".parquet"]
]

if not files:
    print("No CSV or Parquet files found in:", DATA_DIR)

for file_path in files:
    print(f"\nChecking: {file_path.relative_to(BASE_DIR)}")

    try:
        if file_path.suffix.lower() == ".csv":
            df = pd.read_csv(file_path, nrows=5)
            columns = list(df.columns)
            dtypes = df.dtypes.astype(str).to_dict()

        else:
            try:
                import pyarrow.parquet as pq
                parquet_file = pq.ParquetFile(file_path)
                columns = parquet_file.schema.names
                dtypes = {
                    field.name: str(field.type)
                    for field in parquet_file.schema
                }
            except ImportError:
                print("  pyarrow unavailable; install it to inspect Parquet schemas.")
                continue

        matched = [
            col for col in columns
            if any(word in str(col).lower() for word in KEYWORDS)
        ]

        print("  Total columns:", len(columns))
        print("  Relevant columns:", matched if matched else "None")
        print("  All columns:", columns)

        for col in columns:
            all_columns.append({
                "file": str(file_path.relative_to(BASE_DIR)),
                "column": col,
                "dtype": dtypes.get(col, "unknown"),
                "keyword_match": any(
                    word in str(col).lower() for word in KEYWORDS
                )
            })

        audit_rows.append({
            "file": str(file_path.relative_to(BASE_DIR)),
            "file_type": file_path.suffix.lower(),
            "total_columns": len(columns),
            "relevant_columns": ", ".join(map(str, matched)),
            "all_columns": ", ".join(map(str, columns))
        })

    except Exception as error:
        print("  ERROR:", error)
        audit_rows.append({
            "file": str(file_path.relative_to(BASE_DIR)),
            "file_type": file_path.suffix.lower(),
            "total_columns": None,
            "relevant_columns": "ERROR",
            "all_columns": str(error)
        })

# Save reports
pd.DataFrame(audit_rows).to_csv(
    REPORT_DIR / "cooling_file_audit.csv", index=False
)

pd.DataFrame(all_columns).to_csv(
    REPORT_DIR / "cooling_column_audit.csv", index=False
)

print("\n" + "=" * 65)
print("AUDIT COMPLETED")
print("Reports saved in:", REPORT_DIR)
print("=" * 65)
