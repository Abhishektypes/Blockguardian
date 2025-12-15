import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pickle

# Load new dataset
df = pd.read_csv("Complete.csv")

# Drop Index and Address (not needed for training)
if 'Index' in df.columns:
    df = df.drop(columns=['Index'])

if 'Address' in df.columns:
    df = df.drop(columns=['Address'])

# Separate features & target
X_df = df.drop(columns=['FLAG'])
y = df['FLAG']

# CLEAN THE DATA:
# - replace empty strings or spaces with NaN
# - convert all columns to numeric
X_df = X_df.replace(r'^\s*$', np.nan, regex=True)

# Convert all columns to numeric, coerce errors to NaN
for col in X_df.columns:
    X_df[col] = pd.to_numeric(X_df[col], errors='coerce')

# Fill any NaNs with zero
X_df.fillna(0, inplace=True)

# Save feature names
with open("model_features.pkl", "wb") as f:
    pickle.dump(list(X_df.columns), f)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_df)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y)

# Save model
with open("rl_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained & saved using Complete.csv")

