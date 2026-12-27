import pytest
from fastapi.testclient import TestClient

from nk_sim.api import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "nk-contingency-sim"


def test_benchmark_network_endpoint():
    response = client.get("/networks/benchmark")
    assert response.status_code == 200
    payload = response.json()
    assert payload["n_nodes"] == 20
    assert payload["n_edges"] == 32
    assert payload["total_generation"] == payload["total_demand"]
    assert len(payload["nodes"]) == 20
    assert len(payload["edges"]) == 32


def test_simulate_endpoint_exhaustive_k1():
    response = client.post(
        "/simulate",
        json={
            "k": 1,
            "workers": 1,
            "batch_size": 16,
            "mode": "exhaustive",
            "include_mitigations": False,
            "max_ranked": 5,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["n_contingencies"] == 32
    assert len(payload["ranked"]) == 5
    assert payload["ranked"][0]["risk_score"] >= payload["ranked"][-1]["risk_score"]


def test_simulate_endpoint_rejects_invalid_k():
    response = client.post("/simulate", json={"k": 0})
    assert response.status_code == 422


def test_simulate_endpoint_python_and_cpp_backends():
    body = {
        "k": 1,
        "workers": 1,
        "mode": "exhaustive",
        "include_mitigations": False,
        "max_ranked": 5,
    }
    python_response = client.post("/simulate", json={**body, "backend": "python"})
    assert python_response.status_code == 200
    assert python_response.json()["backend"] == "python"

    health = client.get("/health").json()
    if not health["cpp_available"]:
        pytest.skip("C++ backend is not compiled")
    cpp_response = client.post("/simulate", json={**body, "backend": "cpp", "workers": 2})
    assert cpp_response.status_code == 200
    assert cpp_response.json()["backend"] == "cpp"
    assert cpp_response.json()["n_contingencies"] == python_response.json()["n_contingencies"]
    assert (
        cpp_response.json()["ranked"][0]["failed_edges"]
        == python_response.json()["ranked"][0]["failed_edges"]
    )


def test_simulate_endpoint_seeded_sample():
    body = {
        "k": 4,
        "workers": 1,
        "mode": "sample",
        "seed": 99,
        "sample_size": 20,
        "include_mitigations": False,
        "max_ranked": 10,
    }
    first = client.post("/simulate", json=body)
    second = client.post("/simulate", json=body)
    assert first.status_code == 200
    assert first.json()["n_contingencies"] == 20
    assert first.json()["ranked"] == second.json()["ranked"]
