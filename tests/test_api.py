from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["service"] == "UK Food Price Pressure API"


def test_health_returns_status():
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()
