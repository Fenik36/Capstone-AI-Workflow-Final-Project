def test_training_creates_artifacts(tmp_path):
    csv = tmp_path / "data.csv"
    csv.write_text("country,year_month,sales\nA,2020-01-01,100\nA,2020-02-01,110\nA,2020-03-01,120\n")
    from app.model.train import run_training
    meta = run_training(data_path=str(csv), out_dir=str(tmp_path / "artifacts"))
    assert "best_model" in meta
    assert (tmp_path / "artifacts" / "best_model.joblib").exists()
