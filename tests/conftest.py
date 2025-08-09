import pytest
import os
import tempfile
import shutil
from app import app as flask_app
import json

@pytest.fixture(scope="session")
def temp_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d)

@pytest.fixture
def client(monkeypatch, temp_dir):
    monkeypatch.setenv("MODEL_PATH", os.path.join(temp_dir, "best_model.joblib"))
    import joblib
    from sklearn.dummy import DummyRegressor
    model = DummyRegressor(strategy="mean")
    X = [[0,0,0],[1,1,1]]
    y = [100.0, 200.0]
    model.fit(X, y)
    joblib.dump(model, os.path.join(temp_dir, "best_model.joblib"))
    meta = {"model_version": "test-v1", "feature_cols": ["lag_1","roll_3","country_code"], "country_features": {"Italy": {"lag_1":100.0,"roll_3":110.0,"country_code":0}}, "baseline_mse":0.0}
    with open(os.path.join(temp_dir, "metadata.json"), "w") as f:
        json.dump(meta, f)
    flask_app.config['TESTING'] = True
    with flask_app.test_client() as client:
        yield client
