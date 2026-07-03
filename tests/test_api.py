import pytest
from fastapi.testclient import TestClient
from src.api.main import app

@pytest.fixture(scope="module")
def client():
    """Fixture that yields a TestClient while triggering FastAPI lifespan events.
    
    Lifespan events load the machine learning model and scaler artifacts.
    """
    with TestClient(app) as c:
        yield c

def test_health_endpoint(client):
    """Tests the health check endpoint returns correct operational status when model is loaded."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "detail" in data

def test_predict_endpoint_success(client):
    """Tests predicting a transaction with a valid schema."""
    valid_payload = {
        "Time": 406.0,
        "V1": -2.31222654,
        "V2": 1.95199201,
        "V3": -1.60985073,
        "V4": 3.99790558,
        "V5": -0.52218786,
        "V6": -1.42654531,
        "V7": -2.5373873,
        "V8": 1.39165744,
        "V9": -2.77008927,
        "V10": -2.77227214,
        "V11": 3.2020332,
        "V12": -2.89990738,
        "V13": -0.59522188,
        "V14": -4.28925378,
        "V15": 0.38972412,
        "V16": -1.14074718,
        "V17": -2.83005567,
        "V18": -0.01682247,
        "V19": 0.4169557,
        "V20": 0.12691056,
        "V21": 0.51723237,
        "V22": -0.03504937,
        "V23": -0.46521108,
        "V24": 0.3201982,
        "V25": 0.04451917,
        "V26": 0.1778398,
        "V27": 0.261145,
        "V28": -0.14327587,
        "Amount": 239.93
    }
    
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    
    data = response.json()
    assert "fraud_probability" in data
    assert "is_fraud" in data
    assert "threshold_used" in data
    
    assert isinstance(data["fraud_probability"], float)
    assert isinstance(data["is_fraud"], bool)
    assert isinstance(data["threshold_used"], float)

def test_predict_endpoint_validation_error(client):
    """Tests that sending a payload missing a required column returns 422 validation error."""
    invalid_payload = {
        "Time": 1.0,
        "V1": 0.0, "V2": 0.0, "V3": 0.0, "V4": 0.0, "V5": 0.0, "V6": 0.0, "V7": 0.0, "V8": 0.0,
        "V9": 0.0, "V10": 0.0, "V11": 0.0, "V12": 0.0, "V13": 0.0, "V14": 0.0, "V15": 0.0, "V16": 0.0,
        "V17": 0.0, "V18": 0.0, "V19": 0.0, "V20": 0.0, "V21": 0.0, "V22": 0.0, "V23": 0.0, "V24": 0.0,
        "V25": 0.0, "V26": 0.0, "V27": 0.0, "V28": 0.0
    }
    
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422

def test_predict_custom_threshold(client):
    """Tests that the custom threshold Query parameter is properly respected."""
    valid_payload = {
        "Time": 406.0,
        "V1": 0.0, "V2": 0.0, "V3": 0.0, "V4": 0.0, "V5": 0.0, "V6": 0.0, "V7": 0.0, "V8": 0.0,
        "V9": 0.0, "V10": 0.0, "V11": 0.0, "V12": 0.0, "V13": 0.0, "V14": 0.0, "V15": 0.0, "V16": 0.0,
        "V17": 0.0, "V18": 0.0, "V19": 0.0, "V20": 0.0, "V21": 0.0, "V22": 0.0, "V23": 0.0, "V24": 0.0,
        "V25": 0.0, "V26": 0.0, "V27": 0.0, "V28": 0.0, "Amount": 10.0
    }
    
    response = client.post("/predict?threshold=0.95", json=valid_payload)
    assert response.status_code == 200
    data = response.json()
    assert data["threshold_used"] == 0.95
