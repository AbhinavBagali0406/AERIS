# src/telemetry_loader.py
import os
import pandas as pd
from typing import Dict, Any

PARQUET_PATH = "data/processed/aeris_person1_engine_state_degradation_rul.parquet"
CSV_FALLBACK_PATH = "aeris_person1_engine_state_degradation_rul.csv"

class TelemetryLoader:
    def __init__(self):
        self.data_path = PARQUET_PATH if os.path.exists(PARQUET_PATH) else CSV_FALLBACK_PATH

    def get_frame_by_index(self, index: int) -> Dict[str, Any]:
        """Fetch a single telemetry frame by row index."""
        if self.data_path.endswith(".parquet"):
            df_frame = pd.read_parquet(self.data_path)
            if index < 0 or index >= len(df_frame):
                raise IndexError(f"Frame index {index} out of bounds (0 to {len(df_frame)-1}).")
            row = df_frame.iloc[index].to_dict()
        else:
            # Skip nrows up to index without dropping header (skiprows=range(1, index + 1))
            if index == 0:
                df_frame = pd.read_csv(self.data_path, nrows=1)
            else:
                df_frame = pd.read_csv(self.data_path, skiprows=range(1, index + 1), nrows=1)
            row = df_frame.iloc[0].to_dict()

        # Extract values with fallback keys matching Person 1 dataset columns
        actual_egt = row.get("egt_mean") if pd.notna(row.get("egt_mean")) else row.get("actual_egt", row.get("egt", 0.0))
        expected_egt = row.get("expected_egt") if pd.notna(row.get("expected_egt")) else 0.0
        residual = row.get("deviation") if pd.notna(row.get("deviation")) else row.get("egt_residual", (actual_egt - expected_egt))

        return {
            "index": index,
            "engine_state": str(row.get("engine_state", "NORMAL")),
            "degradation_index": float(row.get("degradation_index", 0.0)) if pd.notna(row.get("degradation_index")) else 0.0,
            "degradation_rate": float(row.get("degradation_rate", 0.0)) if pd.notna(row.get("degradation_rate")) else 0.0,
            "rul_percent": float(row.get("rul_percent")) if pd.notna(row.get("rul_percent")) else None,
            "rul_status": str(row.get("rul_status", "UNKNOWN")),
            "rul_projected_steps": float(row.get("rul_projected_steps")) if pd.notna(row.get("rul_projected_steps")) else None,
            "rul_projection_status": str(row.get("rul_projection_status", "NO_FINITE_PROJECTION")),
            "rul_validity": bool(row.get("rul_validity", False)),
            "actual_egt": float(actual_egt),
            "expected_egt": float(expected_egt),
            "egt_residual": float(residual),
            "rpm": float(row.get("rpm", 0.0)) if pd.notna(row.get("rpm")) else 0.0,
            "fuel_flow": float(row.get("fuel_flow", 0.0)) if pd.notna(row.get("fuel_flow")) else 0.0,
            "cht_mean": float(row.get("cht_mean", 0.0)) if pd.notna(row.get("cht_mean")) else 0.0,
            "source_dataset": str(row.get("source_dataset", "CAFUC2"))
        }

telemetry_loader = TelemetryLoader()