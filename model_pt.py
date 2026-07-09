import pandas as pd
import numpy as np
import re
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("1. Ładowanie i czyszczenie danych...")
df = pd.read_csv(r"C:\Users\karol\Desktop\Insurance claims data.csv")
df = df.drop(columns=['policy_id'])
def extract_first_number(text):
    try:
        return float(re.findall(r'\d+\.?\d*', str(text))[0])
    except:
        return 0.0


df['max_torque_clean'] = df['max_torque'].apply(extract_first_number)
df['max_power_clean'] = df['max_power'].apply(extract_first_number)
df = df.drop(columns=['max_torque', 'max_power'])

yes_no_cols = [col for col in df.columns if col.startswith('is_') or col == 'rear_brakes_type']
df = df.replace({'Yes': 1, 'No': 0})
df = pd.get_dummies(df, drop_first=True)

X = df.drop(columns=['claim_status']).values.astype(np.float32)
y = df['claim_status'].values.astype(np.float32).reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(f"Dane gotowe. Mamy {X_train.shape[1]} cech wejściowych.")
print("2. Budowa potoku danych PyTorch...")


class InsuranceDataset(Dataset):
    def __init__(self, features, targets):
        self.features = torch.tensor(features)
        self.targets = torch.tensor(targets)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


train_dataset = InsuranceDataset(X_train, y_train)
test_dataset = InsuranceDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
class RiskScoringModel(nn.Module):
    def __init__(self, input_size):
        super(RiskScoringModel, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


input_shape = X_train.shape[1]
model = RiskScoringModel(input_size=input_shape)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("3. Rozpoczynamy trening...")
epochs = 15

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()


    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for val_inputs, val_labels in test_loader:
            val_outputs = model(val_inputs)
            loss = criterion(val_outputs, val_labels)
            val_loss += loss.item()

    print(
        f"Epoch {epoch + 1}/{epochs} | Train Loss: {running_loss / len(train_loader):.4f} | Val Loss: {val_loss / len(test_loader):.4f}")

torch.save(model.state_dict(), "insurance_risk_model.pth")
print("\nModel zapisany pomyślnie jako 'insurance_risk_model.pth'!")