# find_anomalies.py
import pandas as pd

parquet_path = "data/processed/aeris_person1_engine_state_degradation_rul.parquet"
df = pd.read_parquet(parquet_path)

# Filter rows where engine_state is NOT NORMAL
anomalies = df[df["engine_state"] != "NORMAL"]

print(f"Total rows: {len(df)}")
print(f"Total anomaly rows found: {len(anomalies)}")
print("\nFirst 10 Anomaly Frame Indices:")
print(anomalies[["engine_state", "rul_status", "degradation_index"]].head(10))