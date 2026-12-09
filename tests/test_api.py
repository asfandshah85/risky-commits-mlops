"""Integration tests for the scoring API (run against a small test model)."""

COMMIT = {"project": "apache/kafka", "fix": False, "author_date": 1546300800, "la": 420, "ld": 35,
          "nf": 9, "nd": 3, "ns": 1, "ent": 2.4, "ndev": 4, "age": 30, "nuc": 12,
          "aexp": 150, "arexp": 120, "asexp": 20}


def test_health(api_client):
    r = api_client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_returns_score_and_decision(api_client):
    r = api_client.post("/predict", json=COMMIT)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["risk_score"] <= 1
    assert body["flag_for_review"] == (body["risk_score"] >= body["threshold"])
    assert body["risk_level"] in {"low", "medium", "high"}


def test_optional_metrics_can_be_missing(api_client):
    minimal = {k: COMMIT[k] for k in ("project", "author_date", "la", "ld", "nf")}
    assert api_client.post("/predict", json=minimal).status_code == 200


def test_negative_input_rejected(api_client):
    assert api_client.post("/predict", json={**COMMIT, "la": -3}).status_code == 422


def test_impossible_entropy_rejected(api_client):
    assert api_client.post("/predict", json={**COMMIT, "nf": 1, "ent": 3.0}).status_code == 422


def test_batch(api_client):
    r = api_client.post("/predict/batch", json=[COMMIT, {**COMMIT, "la": 2, "ld": 1, "nf": 1, "ent": 0}])
    assert r.status_code == 200 and len(r.json()) == 2


def test_model_info_and_metrics(api_client):
    assert api_client.get("/model").json()["name"] == "test-model"
    text = api_client.get("/metrics").text
    assert "predictions_total" in text and "flag_rate" in text
