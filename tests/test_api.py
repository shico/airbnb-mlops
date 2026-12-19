import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.train import save_pipeline


@pytest.fixture
def client(fitted_pipeline, tmp_path, monkeypatch):
    # сохраняю маленькую модель во временную папку и говорю api брать ее
    model_path = tmp_path / "model.pkl"
    save_pipeline(fitted_pipeline, model_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    # testclient поднимает api в том же процессе, docker и uvicorn не нужны
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict(client, fitted_pipeline, valid_listing):
    response = client.post("/predict", json=valid_listing)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"price"}
    expected = fitted_pipeline.predict(pd.DataFrame([valid_listing]))[0]
    assert body["price"] == pytest.approx(expected, abs=0.01)


def test_predict_with_missing_optional_fields(client, valid_listing):
    del valid_listing["bathrooms"]
    del valid_listing["beds"]
    response = client.post("/predict", json=valid_listing)
    assert response.status_code == 200
    assert response.json()["price"] > 0


@pytest.mark.parametrize(
    "change",
    [{"accommodates": 0}, {"accommodates": "много"}, {"bedrooms": -1}, {"price": 100}],
)
def test_predict_bad_input_returns_422(client, valid_listing, change):
    response = client.post("/predict", json={**valid_listing, **change})
    assert response.status_code == 422


def test_predict_without_required_field_returns_422(client, valid_listing):
    del valid_listing["room_type"]
    assert client.post("/predict", json=valid_listing).status_code == 422
