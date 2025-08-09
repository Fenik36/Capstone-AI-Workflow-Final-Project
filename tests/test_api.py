def test_get_all_countries(client):
    r = client.get("/predict")
    assert r.status_code == 200
    data = r.get_json()
    assert "prediction" in data

def test_get_specific_country(client):
    r = client.get("/predict?country=Italy")
    assert r.status_code == 200
    data = r.get_json()
    assert data["country"] == "Italy"

def test_post_predict(client):
    payload = {"lag_1": 100.0, "roll_3": 110.0, "country_code": 0}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.get_json()
    assert "prediction" in data
