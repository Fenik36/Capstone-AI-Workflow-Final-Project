# Capstone: Sales Forecasting API (Global Superstore)

This repository is a ready-to-run capstone project that ingests the Global Superstore dataset (or synthetic fallback),
aggregates to monthly, trains forecasting models, and serves predictions via a Flask API.

## Quickstart

1. Create a Python virtualenv and install dependencies:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Option A - Kaggle dataset (recommended)
- Configure Kaggle CLI with `~/.kaggle/kaggle.json`.
- Download and aggregate:
```bash
python app/ingest/ingest_data.py --kaggle --kaggle-slug vivek468/superstore-dataset-final --file "Sample - Superstore.csv"
```

3. Option B - Synthetic fallback:
```bash
python scripts/generate_synthetic.py --out data/dataset.csv
```

4. Train:
```bash
python app/model/train.py
```

5. Run API:
```bash
export MODEL_PATH=app/model/artifacts/best_model.joblib
python app/app.py
# or with docker:
docker build -t capstone-ai-workflow .
docker run -p 5000:5000 capstone-ai-workflow
```

6. Test:
```bash
./run_tests.sh
```

## Notes
- The `reports/figures/model_vs_baseline.png` is produced by training.
- If you use synthetic data, document it in your submission for reviewers.
