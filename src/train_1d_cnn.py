import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, classification_report

# 1. Load Data
DATA_DIR = r"D:\Abhinav\RNSIT\SIH26\DT\aeris"
df = pd.read_csv(os.path.join(DATA_DIR, "ngafid_xgb_features.csv"))

# Handle feature names (aligning sensor_ / s_)
df = df.rename(columns={c: c.replace("sensor_", "s_") for c in df.columns if c.startswith("sensor_")})

meta_cols = ['flight_id', 'target_class', 'binary_label', 'label_hierarchy']
feature_cols = [c for c in df.columns if c not in meta_cols]

X_raw = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
y = df['binary_label'].values

# 2. Advanced Preprocessing: Robust Scaling (handles outliers better than StandardScaler)
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X_raw)

# Group the 117 features into 9 statistical channels (e.g. mean, std, max, min, diff) 
# instead of 1 flat dummy dimension.
num_samples = X_scaled.shape[0]
num_features = X_scaled.shape[1]
channels = 9
timesteps = num_features // channels  # ~13 sensor channels

# Reshape into a true 3D spatial tensor: (samples, channels=9, timesteps=13)
X_reshaped = X_scaled[:, :channels * timesteps].reshape(num_samples, channels, timesteps)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_reshaped, y, test_size=0.20, random_state=42, stratify=y
)

# Convert to Tensors
train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.float32))

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# 3. Enhanced Deep 1D-CNN Architecture
class Structured1DCNN(nn.Module):
    def __init__(self, in_channels, seq_len):
        super(Structured1DCNN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.SiLU()  # Swish activation for smoother gradients
        
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.dropout = nn.Dropout(0.4)
        
        self.fc1 = nn.Linear(128 * 4, 64)
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x

# 4. Training Execution
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Structured1DCNN(in_channels=channels, seq_len=timesteps).to(device)
criterion = nn.BCELoss()
optimizer = optim.AdamW(model.parameters(), lr=0.0008, weight_decay=1e-3)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

print(f"Training Structured 1D-CNN on {device}...")
epochs = 30

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device).unsqueeze(1)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
    
    epoch_loss = running_loss / len(train_loader.dataset)
    scheduler.step(epoch_loss)
    
    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}")

# 5. Evaluation
model.eval()
all_probs = []
with torch.no_grad():
    for inputs, _ in test_loader:
        inputs = inputs.to(device)
        probs = model(inputs).cpu().numpy()
        all_probs.extend(probs)

all_probs = np.array(all_probs).flatten()
auc_score = roc_auc_score(y_test, all_probs)

print("\n" + "=" * 50)
print(f"STRUCTURED 1D-CNN TEST ROC-AUC SCORE: {auc_score:.4f}")
print("=" * 50)

preds = (all_probs >= 0.52).astype(int)
print(classification_report(y_test, preds, target_names=['Normal Flight', 'Anomaly / Fault']))