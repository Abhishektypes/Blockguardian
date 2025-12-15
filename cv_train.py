import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_validate, StratifiedKFold
import argparse


def run_cv(csv_path="Complete.csv", n_splits=10, random_state=42, save_results=True):
    df = pd.read_csv(csv_path)

    # Basic cleaning (aligns with train_model.py / utils.py)
    if 'Index' in df.columns:
        df = df.drop(columns=['Index'])
    if 'Address' in df.columns:
        df = df.drop(columns=['Address'])

    if 'FLAG' not in df.columns:
        raise ValueError("Target column 'FLAG' not found in the dataset.")

    X = df.drop(columns=['FLAG'])
    y = df['FLAG']

    # Replace empty strings/spaces with NaN
    X = X.replace(r'^\s*$', np.nan, regex=True)

    # Convert columns to numeric and fill NaNs
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    X.fillna(0, inplace=True)

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clf = RandomForestClassifier(n_estimators=100, random_state=random_state)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = ['accuracy', 'f1', 'precision', 'recall']

    print(f"Running {n_splits}-fold Stratified CV on {csv_path} with {clf.__class__.__name__}...\n")

    scores = cross_validate(clf, X_scaled, y, cv=cv, scoring=scoring, return_train_score=False, n_jobs=-1)

    results = {}
    for metric in scoring:
        vals = scores[f'test_{metric}']
        results[metric] = {
            'mean': float(vals.mean()),
            'std': float(vals.std()),
            'all_folds': [float(v) for v in vals]
        }
        print(f"{metric}: mean={vals.mean():.4f}, std={vals.std():.4f}")

    if save_results:
        out = []
        n_folds = len(scores['test_accuracy'])
        for i in range(n_folds):
            row = { 'fold': i+1 }
            for metric in scoring:
                row[metric] = float(scores[f'test_{metric}'][i])
            out.append(row)
        pd.DataFrame(out).to_csv('cv_results.csv', index=False)
        print('\nSaved per-fold results to cv_results.csv')

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run Stratified K-Fold CV for fraud detection dataset')
    parser.add_argument('--csv', type=str, default='Complete.csv', help='Path to dataset CSV')
    parser.add_argument('--folds', type=int, default=10, help='Number of folds')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()

    run_cv(csv_path=args.csv, n_splits=args.folds, random_state=args.seed)
