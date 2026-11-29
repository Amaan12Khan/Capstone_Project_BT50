
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "pm100" / "pm100_job_energy_candidates.csv"
OUTPUT_DIR = ROOT / "reports"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(INPUT)

print("=" * 70)
print("PM100 ENERGY CANDIDATE VALIDATION")
print("=" * 70)

print("\nDATASET SHAPE:", df.shape)
print("\nCOLUMNS:")
print(df.columns.tolist())

# 1. Missing values
print("\n1. MISSING VALUES")
print(df.isnull().sum())

# 2. Energy distribution
print("\n2. ENERGY DISTRIBUTION")
print(df["observed_energy_kwh"].describe(
    percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
))

# 3. Coverage above 1
print("\n3. SAMPLE COVERAGE")
print(df["sample_coverage"].describe())

print(
    "Coverage > 1:",
    (df["sample_coverage"] > 1).sum()
)

# 4. Energy per allocated node
df["energy_per_node_kwh"] = (
    df["observed_energy_kwh"] /
    df["num_nodes_alloc"].replace(0, np.nan)
)

print("\n4. ENERGY PER NODE")
print(df["energy_per_node_kwh"].describe(
    percentiles=[0.50, 0.90, 0.95, 0.99]
))

# 5. Highest energy jobs
high_energy = df.nlargest(
    100, "observed_energy_kwh"
)

high_energy.to_csv(
    OUTPUT_DIR / "pm100_top_100_energy_jobs.csv",
    index=False
)

# 6. Highest energy per node
high_per_node = df.nlargest(
    100, "energy_per_node_kwh"
)

high_per_node.to_csv(
    OUTPUT_DIR / "pm100_top_100_energy_per_node.csv",
    index=False
)

# 7. Energy and runtime correlation
if "run_time" in df.columns:
    print("\n5. ENERGY-RUNTIME CORRELATION")
    print(
        df[["observed_energy_kwh", "run_time"]]
        .corr(method="spearman")
    )

# 8. Energy and node allocation correlation
print("\n6. ENERGY-NODE CORRELATION")
print(
    df[["observed_energy_kwh", "num_nodes_alloc"]]
    .corr(method="spearman")
)

# 9. Group statistics
group_stats = (
    df.groupby("num_nodes_alloc")["observed_energy_kwh"]
    .agg(["count", "mean", "median", "min", "max"])
    .sort_index()
)

group_stats.to_csv(
    OUTPUT_DIR / "pm100_energy_group_validation.csv"
)

print("\nFILES SAVED:")
print("reports/pm100_top_100_energy_jobs.csv")
print("reports/pm100_top_100_energy_per_node.csv")
print("reports/pm100_energy_group_validation.csv")

print("\nVALIDATION COMPLETE")
print("=" * 70)

