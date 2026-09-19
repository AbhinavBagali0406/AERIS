import os
import pickle
import numpy as np
import pandas as pd

class NGAFIDAdapter:
    def __init__(self, model_artifact_path="xgboost_aero_piston_model.pkl"):
        with open(model_artifact_path, "rb") as f:
            artifact = pickle.load(f)
        
        if isinstance(artifact, dict):
            self.model = artifact.get("model", artifact)
            # Retrieve exact feature column list stored in artifact
            self.selected_features = artifact.get("feature_cols") or artifact.get("features") or artifact.get("selected_features")
            self.threshold = artifact.get("threshold", 0.52)
        else:
            self.model = artifact
            self.selected_features = None
            self.threshold = 0.52

        if self.selected_features is None:
            if hasattr(self.model, "get_booster"):
                self.selected_features = self.model.get_booster().feature_names
            elif hasattr(self.model, "feature_names_in_"):
                self.selected_features = list(self.model.feature_names_in_)

    def map_to_standard_telemetry(self, raw_df):
        column_mapping = {
            "E1 RPM": "rpm",
            "E1 FFlow": "fuel_flow",
            "E1 EGT1": "egt",
            "E1 CHT1": "cht",
            "E1 OilT": "oil_temperature",
            "E1 OilP": "oil_pressure",
            "AltMSL": "altitude",
            "OAT": "ambient_temperature"
        }
        return raw_df.rename(columns={k: v for k, v in column_mapping.items() if k in raw_df.columns})

    def run_pipeline(self, ngafid_df, engine_id="NGAFID_ENG_01"):
        df_std = self.map_to_standard_telemetry(ngafid_df)

        # 1. Alias 'sensor_' column names to 's_' to match model training expectations
        prepared_df = ngafid_df.copy()
        renamed_cols = {c: c.replace("sensor_", "s_") for c in prepared_df.columns if c.startswith("sensor_")}
        prepared_df = prepared_df.rename(columns=renamed_cols)

        # 2. Reindex feature matrix against expected features
        X = prepared_df.reindex(columns=self.selected_features, fill_value=0.0)
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        # 3. Model Inference
        anomaly_probs = self.model.predict_proba(X)[:, 1]
        
        # 4. Derive Health Scores & Statuses
        health_scores = np.round((1.0 - anomaly_probs) * 100, 2)
        anomaly_status = np.where(anomaly_probs >= self.threshold, "ANOMALY", "NORMAL")
        
        health_status = []
        for score in health_scores:
            if score >= 85:
                health_status.append("HEALTHY")
            elif score >= 70:
                health_status.append("GOOD")
            elif score >= 50:
                health_status.append("DEGRADED")
            else:
                health_status.append("CRITICAL")

        # 5. Output Standard Schema
        output = pd.DataFrame({
            "source_dataset": "NGAFID",
            "engine_id": engine_id,
            "flight_id": ngafid_df["flight_id"] if "flight_id" in ngafid_df.columns else "NGAFID_FLIGHT",
            "timestamp": ngafid_df["timestamp"] if "timestamp" in ngafid_df.columns else np.arange(len(ngafid_df)),
            "rpm": df_std.get("rpm", np.nan),
            "fuel_flow": df_std.get("fuel_flow", np.nan),
            "egt": df_std.get("egt", np.nan),
            "cht": df_std.get("cht", np.nan),
            "oil_temperature": df_std.get("oil_temperature", np.nan),
            "oil_pressure": df_std.get("oil_pressure", np.nan),
            "altitude": df_std.get("altitude", np.nan),
            "ambient_temperature": df_std.get("ambient_temperature", np.nan),
            "health_score": health_scores,
            "health_status": health_status,
            "anomaly_status": anomaly_status,
            "fault_type": np.where(anomaly_status == "ANOMALY", "EGT/Piston Anomaly", "None"),
            "fault_severity": np.where(anomaly_probs >= 0.8, "HIGH", np.where(anomaly_probs >= self.threshold, "MEDIUM", "LOW"))
        })

        return output

if __name__ == "__main__":
    DATA_DIR = r"D:\Abhinav\RNSIT\SIH26\DT\aeris"
    feature_csv_path = os.path.join(DATA_DIR, "ngafid_xgb_features.csv")
    
    adapter = NGAFIDAdapter(os.path.join(DATA_DIR, "xgboost_aero_piston_model.pkl"))
    ngafid_features_df = pd.read_csv(feature_csv_path)
    
    standardized_output = adapter.run_pipeline(ngafid_features_df)
    
    output_path = os.path.join(DATA_DIR, "ngafid_aeris_standardized_output.csv")
    standardized_output.to_csv(output_path, index=False)
    
    print("SUCCESS: Standardized output saved to:", output_path)
    print("\nHealth Status Breakdown:")
    print(standardized_output['health_status'].value_counts())
    print("\nAnomaly Status Breakdown:")
    print(standardized_output['anomaly_status'].value_counts()) 