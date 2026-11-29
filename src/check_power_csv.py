
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

files = [
    os.path.join(BASE_DIR, "data", "pm100", "power_training_data.csv"),
    os.path.join(BASE_DIR, "data", "pm100", "pm100_job_features.csv"),
]

for path in files:
    print("\n" + "=" * 60)
    print("FILE:", path)

    df = pd.read_csv(path, nrows=5)

    print("\nColumns:")
    for col in df.columns:
        print(repr(col))

    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))
