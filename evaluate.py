import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from model_pt import RiskScoringModel, extract_first_number
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(r"C:\Users\karol\Desktop\Insurance claims data.csv")
df = df.drop(columns=['policy_id'])
df['max_torque_clean'] = df['max_torque'].apply(extract_first_number)
df['max_power_clean'] = df['max_power'].apply(extract_first_number)
df = df.drop(columns=['max_torque', 'max_power'])
df = df.replace({'Yes': 1, 'No': 0})
df = pd.get_dummies(df, drop_first=True)

X = df.drop(columns=['claim_status']).values.astype(np.float32)
y = df['claim_status'].values.astype(np.float32)

_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
scaler.fit(X)
X_test_scaled = scaler.transform(X_test)
model = RiskScoringModel(input_size=X_test.shape[1])
model.load_state_dict(torch.load("insurance_risk_model.pth"))
model.eval()

with torch.no_grad():
    X_tensor = torch.tensor(X_test_scaled)
    logits = model(X_tensor).squeeze()
    probabilities = torch.sigmoid(logits).numpy()
    predictions = (probabilities > 0.15).astype(int)

cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Bezpieczny (0)', 'Ryzykowny (1)'],
            yticklabels=['Bezpieczny (0)', 'Ryzykowny (1)'])
plt.ylabel('Prawdziwy Status Klienta')
plt.xlabel('Przewidywanie Modelu AI')
plt.title('Macierz Konfuzji - Ocena Ryzyka Ubezpieczeniowego')
plt.show()