"""
Unit tests for FastAPI endpoints, chat completions, streaming, and Prometheus metrics.
"""

import pytest
from fastapi.testclient import TestClient
from oplftsf.config.schema import ServingConfig
from oplftsf.serve.api import create_app


@pytest.fixture
def client():
    config = ServingConfig(port=8080)
    app = create_app(config)
    return TestClient(app)


def test_health_endpoint(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "HEALTHY"


def test_root_ui_endpoint(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    assert "oplftsf" in response.text


def test_models_and_adapters_endpoints(client: TestClient):
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    assert len(resp.json()["data"]) >= 1

    # Load adapter
    load_resp = client.post("/v1/adapters/load", json={"adapter_id": "llama3-logistics"})
    assert load_resp.status_code == 200

    adapters_resp = client.get("/v1/adapters")
    assert adapters_resp.status_code == 200
    assert "llama3-logistics" in adapters_resp.json()["active_adapters"]


def test_chat_completions_endpoint(client: TestClient):
    payload = {
        "model": "llama3-logistics",
        "messages": [
            {"role": "user", "content": "Extract invoice fields for INV-101"}
        ],
        "max_tokens": 64
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert len(data["choices"]) > 0


def test_prometheus_metrics_endpoint(client: TestClient):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "oplftsf_requests_total" in resp.text
    assert "oplftsf_gpu_vram_saved_gb" in resp.text
