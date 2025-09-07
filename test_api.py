from fastapi.testclient import TestClient

from app.api.app import app

client = TestClient(app)


def test_health():
    """Health endpoint should return ok=True"""
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"ok": True}


def test_predict_structure():
    """Predict endpoint should return label + probs dict"""
    payload = {"subject": "URGENT: Need help", "snippet": "Please reply today"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "label" in data
    assert "probs" in data
    assert isinstance(data["probs"], dict)
