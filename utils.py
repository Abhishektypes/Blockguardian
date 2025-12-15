# utils.py

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

def load_rl_model(path="rl_model.pkl"):
    with open(path, "rb") as f:
        model = pickle.load(f)
    return model

def preprocess_data(df):
    # Drop unnecessary columns
    if 'Index' in df.columns:
        df = df.drop(columns=['Index'])

    if 'Address' in df.columns:
        df = df.drop(columns=['Address'])

    if 'FLAG' in df.columns:
        df = df.drop(columns=['FLAG'])

    # Load training feature list
    with open("model_features.pkl", "rb") as f:
        training_columns = pickle.load(f)

    # Keep only training columns
    df = df[training_columns]

    # CLEAN THE DATA:
    # Replace empty strings or spaces with NaN
    df = df.replace(r'^\s*$', np.nan, regex=True)

    # Convert all columns to numeric safely
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Fill any missing values with zero
    df.fillna(0, inplace=True)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df)

    return pd.DataFrame(scaled, columns=training_columns)

def predict_with_rl_model(model, X):
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]
    return preds, probs
