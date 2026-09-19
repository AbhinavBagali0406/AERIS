# src/convert_to_parquet.py
import os
import pandas as pd

CSV_PATH = "aeris_person1_engine_state_degradation_rul.csv"
PARQUET_PATH = "data/processed/aeris_person1_engine_state_degradation_rul.parquet"

def convert_csv_to_parquet():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Source file {CSV_PATH} not found.")

    print(f"Reading {CSV_PATH} into memory...")
    # Read core Person 1 telemetry & degradation parameters
    df = pd.read_csv(CSV_PATH, low_memory=False)

    os.makedirs(os.path.dirname(PARQUET_PATH), exist_ok=True)
    
    print(f"Converting to optimized Parquet format at {PARQUET_PATH}...")
    df.to_parquet(PARQUET_PATH, engine="pyarrow", compression="snappy", index=True)
    print("Conversion complete!")

if __name__ == "__main__":
    convert_csv_to_parquet()