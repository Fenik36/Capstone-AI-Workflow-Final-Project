import os
import json
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression

def load_monthly_data(path="data/dataset.csv"):
    df = pd.read_csv(path, parse_dates=["year_month"])
    return df

def create_features(df, lags=(1,3,12)):
    out = []
    countries = df['country'].unique()
    for c in countries:
        d = df[df['country']==c].sort_values('year_month').reset_index(drop=True).copy()
        for lag in lags:
            d[f"lag_{lag}"] = d['sales'].shift(lag)
        d['roll_3'] = d['sales'].rolling(3).mean().shift(1)
        d['roll_6'] = d['sales'].rolling(6).mean().shift(1)
        d['target'] = d['sales'].shift(-1)
        d['country_code'] = pd.factorize(d['country'])[0]
        out.append(d.dropna(subset=['target']))
    feat = pd.concat(out, ignore_index=True)
    feature_cols = [c for c in feat.columns if c not in ['country','year_month','sales','target']]
    return feat, feature_cols

def baseline_pred(y_train, X_test):
    if 'lag_1' in X_test.columns:
        return X_test['lag_1'].values
    return np.full(len(X_test), fill_value=y_train.mean())

def run_training(data_path="data/dataset.csv", out_dir="app/model/artifacts"):
    os.makedirs(out_dir, exist_ok=True)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    df = load_monthly_data(data_path)
    feat_df, feature_cols = create_features(df)
    feat_df = feat_df.sort_values('year_month')
    X = feat_df[feature_cols]
    y = feat_df['target'].values

    from sklearn.model_selection import TimeSeriesSplit
    tscv = TimeSeriesSplit(n_splits=3)
    splits = list(tscv.split(X))
    train_idx, test_idx = splits[-1]
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    y_baseline = baseline_pred(y_train, X_test)
    mse_baseline = mean_squared_error(y_test, y_baseline)

    models = {
        "lin": LinearRegression(),
        "rf": RandomForestRegressor(n_estimators=100, random_state=42),
        "gb": GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        results[name] = {"mse": float(mse)}
        joblib.dump(model, os.path.join(out_dir, f"{name}.joblib"))

    best_name = min(results, key=lambda k: results[k]["mse"])
    best_model = joblib.load(os.path.join(out_dir, f"{best_name}.joblib"))
    joblib.dump(best_model, os.path.join(out_dir, "best_model.joblib"))

    sample_country = feat_df.groupby('country').first().reset_index()
    country_features = {}
    for _, row in sample_country.iterrows():
        country_features[row['country']] = {
            "lag_1": float(row.get('lag_1', 0.0)),
            "roll_3": float(row.get('roll_3', 0.0)),
            "country_code": int(row.get('country_code', 0))
        }

    meta = {
        "baseline_mse": float(mse_baseline),
        "models": results,
        "best_model": best_name,
        "model_version": f"{best_name}-v1",
        "feature_cols": feature_cols,
        "country_features": country_features
    }
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    names = ["baseline"] + list(results.keys())
    mses = [mse_baseline] + [results[n]['mse'] for n in results]
    plt.figure(figsize=(6,4))
    plt.bar(names, mses)
    plt.ylabel("MSE")
    plt.title("Model vs Baseline MSE")
    fig_path = os.path.join("reports", "figures", "model_vs_baseline.png")
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    plt.savefig(fig_path)
    print("Saved comparison figure to", fig_path)
    print("Training complete. Best model:", best_name)
    return meta

if __name__ == "__main__":
    print("Running training on data/dataset.csv ...")
    meta = run_training()
    print("Done. Metadata:", meta)
