import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

# 1. Load NGAFID Dataset
DATA_DIR = r"D:\Abhinav\RNSIT\SIH26\DT\aeris"
csv_path = os.path.join(DATA_DIR, "ngafid_xgb_features.csv")

df = pd.read_csv(csv_path)
df = df.rename(columns={c: c.replace("sensor_", "s_") for c in df.columns if c.startswith("sensor_")})

meta_cols = ['flight_id', 'target_class', 'binary_label', 'label_hierarchy']
feature_cols = [c for c in df.columns if c not in meta_cols]

X_raw = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
y_true = df['binary_label'].values  # Used strictly for benchmark evaluation

# 2. Dimensionality Reduction Pipeline (Standard Practice in NGAFID Research)
# High dimensionality (117 features) dilutes Euclidean distance in DBSCAN (Curse of Dimensionality)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

# Compress to top Principal Components explaining ~85-90% variance
pca = PCA(n_components=0.85, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"Dataset shape reduced from {X_scaled.shape[1]} features to {X_pca.shape[1]} PCA components.")

# ==============================================================================
# ALGORITHM 1: DBSCAN (Density-Based Spatial Clustering of Applications with Noise)
# ==============================================================================
print("\n[1/3] Running DBSCAN...")

# eps and min_samples tuned to high-dimensional flight clusters
dbscan = DBSCAN(eps=2.5, min_samples=10)
cluster_labels = dbscan.fit_predict(X_pca)

# In DBSCAN, label -1 indicates "Noise" (Anomalous / Fault Flight)
dbscan_preds = np.where(cluster_labels == -1, 1, 0)
dbscan_auc = roc_auc_score(y_true, dbscan_preds)

print(f"DBSCAN Detected Noise Points (Anomalies): {np.sum(dbscan_preds)} / {len(dbscan_preds)}")
print(f"DBSCAN ROC-AUC Score: {dbscan_auc:.4f}")

# ==============================================================================
# ALGORITHM 2: Isolation Forest
# ==============================================================================
print("\n[2/3] Running Isolation Forest...")

contamination_rate = np.mean(y_true)  # Expected percentage of anomalies (~0.48)
iso_forest = IsolationForest(
    n_estimators=100, 
    contamination=contamination_rate, 
    random_state=42, 
    n_jobs=-1
)

# Isolation Forest returns -1 for outliers and 1 for inliers
iso_raw_preds = iso_forest.fit_predict(X_scaled)
iso_preds = np.where(iso_raw_preds == -1, 1, 0)

# Decision function returns anomaly scores (lower = more anomalous)
iso_scores = -iso_forest.decision_function(X_scaled)
iso_auc = roc_auc_score(y_true, iso_scores)

print(f"Isolation Forest ROC-AUC Score: {iso_auc:.4f}")

# ==============================================================================
# ALGORITHM 3: Local Outlier Factor (LOF)
# ==============================================================================
print("\n[3/3] Running Local Outlier Factor (LOF)...")

lof = LocalOutlierFactor(
    n_neighbors=20, 
    contamination=contamination_rate, 
    n_jobs=-1
)

lof_raw_preds = lof.fit_predict(X_pca)
lof_preds = np.where(lof_raw_preds == -1, 1, 0)

# Negative outlier factor score
lof_scores = -lof.negative_outlier_factor_
lof_auc = roc_auc_score(y_true, lof_scores)

print(f"LOF ROC-AUC Score: {lof_auc:.4f}")

# ==============================================================================
# FINAL BENCHMARK SUMMARY
# ==============================================================================
print("\n" + "=" * 60)
print("NGAFID UNSUPERVISED BENCHMARK RESULTS")
print("=" * 60)
print(f"DBSCAN ROC-AUC           : {dbscan_auc:.4f}")
print(f"Local Outlier Factor AUC  : {lof_auc:.4f}")
print(f"Isolation Forest ROC-AUC  : {iso_auc:.4f}")
print("=" * 60)

print("\nIsolation Forest Classification Report:")
print(classification_report(y_true, iso_preds, target_names=['Normal Flight', 'Anomaly / Fault']))