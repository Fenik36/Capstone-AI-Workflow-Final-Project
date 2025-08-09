import os
import joblib
import pandas as pd
from app.model.utils import load_metadata

class Predictor:
    def __init__(self, model_path=None):
        model_path = model_path or os.environ.get("MODEL_PATH", "app/model/artifacts/best_model.joblib")
        self.model_path = model_path
        self.model = joblib.load(model_path)
        self.artifacts_dir = os.path.dirname(model_path)
        self.metadata = load_metadata(self.artifacts_dir)

    def _make_feature_row(self, country):
        cf = self.metadata.get("country_features", {}).get(country)
        if not cf:
            raise ValueError(f"No features for country {country}")
        cols = self.metadata.get("feature_cols", [])
        row = {}
        for c in cols:
            # simple mapping: use available value or 0
            row[c] = cf.get(c, cf.get(c.replace('country_code','country_code'), 0.0)) if isinstance(cf, dict) else 0.0
        return pd.DataFrame([row])

    def predict_for_country(self, country=None):
        if country:
            X = self._make_feature_row(country)
            pred = float(self.model.predict(X)[0])
            return pred, self.metadata.get("model_version", "unknown")
        else:
            countries = list(self.metadata.get("country_features", {}).keys())
            preds = []
            for c in countries:
                X = self._make_feature_row(c)
                preds.append(float(self.model.predict(X)[0]))
            if not preds:
                raise ValueError("No country data available for combined prediction")
            return float(sum(preds)/len(preds)), self.metadata.get("model_version", "unknown")

    def predict_single(self, payload: dict):
        cols = self.metadata.get("feature_cols", [])
        X = pd.DataFrame([payload])
        missing = [c for c in cols if c not in X.columns]
        if missing:
            raise ValueError("Missing features: " + ", ".join(missing))
        pred = float(self.model.predict(X)[0])
        return pred, self.metadata.get("model_version", "unknown")
