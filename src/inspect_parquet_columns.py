import pyarrow.parquet as pq

parquet_path = "data/pm100/job_table.parquet"

parquet_file = pq.ParquetFile(parquet_path)

print("COMPLETE PARQUET SCHEMA")
print("=======================")
print(parquet_file.schema)

print("\nARROW SCHEMA")
print("============")
print(parquet_file.schema_arrow)

print("\nTOP-LEVEL FIELD DETAILS")
print("=======================")

for field in parquet_file.schema_arrow:
    print(f"\nName: {field.name}")
    print(f"Type: {field.type}")
    print(f"Nullable: {field.nullable}")

    if hasattr(field.type, "value_type"):
        print(f"Nested value type: {field.type.value_type}")