import os
import time
import logging
import yaml
from flask import Flask, request, jsonify, send_from_directory
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from app.predict import Predictor

# load logging config (optional)
cfg_path = os.path.join(os.path.dirname(__file__), "logging_config.yaml")
if os.path.exists(cfg_path):
    with open(cfg_path) as f:
        logging_config = yaml.safe_load(f)
    import logging.config
    logging.config.dictConfig(logging_config)

logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder="../reports", static_url_path="/reports")

MODEL_PATH = os.environ.get("MODEL_PATH", "app/model/artifacts/best_model.joblib")
predictor = Predictor(model_path=MODEL_PATH)

REQUEST_COUNT = Counter("api_request_count", "Total API requests", ['endpoint', 'method'])
REQUEST_LATENCY = Histogram("api_request_latency_seconds", "Request latency", ['endpoint'])
PREDICTION_COUNTER = Counter("prediction_count", "Number of predictions served", ['model_version'])

@app.route("/metrics")
def metrics():
    return generate_latest(), 200, {'Content-Type': CONTENT_TYPE_LATEST}

@app.route("/predict", methods=["GET", "POST"])
def predict():
    start = time.time()
    REQUEST_COUNT.labels(endpoint="/predict", method=request.method).inc()
    try:
        if request.method == "GET":
            country = request.args.get("country")  # None means all countries combined
            pred, model_version = predictor.predict_for_country(country)
            PREDICTION_COUNTER.labels(model_version).inc()
            result = {"prediction": float(pred), "country": country, "model_version": model_version}
            status = 200
        else:
            payload = request.get_json()
            pred, model_version = predictor.predict_single(payload)
            PREDICTION_COUNTER.labels(model_version).inc()
            result = {"prediction": float(pred), "input": payload, "model_version": model_version}
            status = 200
        return jsonify(result), status
    except Exception as e:
        logger.exception("Prediction failed")
        return jsonify({"error": str(e)}), 500
    finally:
        REQUEST_LATENCY.labels(endpoint="/predict").observe(time.time() - start)

@app.route("/reports/<path:filename>")
def reports(filename):
    return send_from_directory(app.static_folder, filename)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=os.environ.get("FLASK_DEBUG") == "1")
