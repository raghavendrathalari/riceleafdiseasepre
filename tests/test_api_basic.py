"""API behaviour when NO model has been trained (the application must stay usable)."""
from tests.conftest import image_bytes


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200 and r.json()["docs"] == "/docs" and r.json()["model_ready"] is False


def test_health(client):
    j = client.get("/health").json()
    assert j["status"] == "ok" and j["model_ready"] is False and j["database"] == "ok"
    assert "Model not trained yet" in j["message"]


def test_swagger_and_openapi(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/", "/health", "/classes", "/predict", "/predict/explain", "/disease/{disease_name}", "/models",
              "/model-comparison", "/history", "/history/{prediction_id}"):
        assert p in paths, p


def test_classes_default_seven_class_field_taxonomy(client):
    j = client.get("/classes").json()
    assert j["trained"] is False
    assert [c["key"] for c in j["classes"]] == [
        "bacterial_leaf_blight", "blast", "brown_spot", "healthy", "leaf_smut", "sheath_blight", "tungro",
    ]


def test_disease_lookup_variants(client):
    for name in ("blast", "Brown Spot", "bacterial-leaf-blight", "TUNGRO", "sheath_blight", "healthy", "leaf smut"):
        r = client.get(f"/disease/{name}")
        assert r.status_code == 200, name
        j = r.json()
        assert j["symptoms"] and j["prevention"] and j["management"] and "not a professional" in j["disclaimer"]


def test_disease_unknown_404(client):
    r = client.get("/disease/unknown")
    assert r.status_code == 404 and r.json()["error"]["code"] == "DISEASE_NOT_FOUND"


def test_predict_without_model_is_503_with_clear_message(client, png_bytes):
    r = client.post("/predict", files={"file": ("leaf.png", png_bytes, "image/png")})
    assert r.status_code == 503
    assert r.json()["error"]["message"] == "Model not trained yet. Please train the model first."


def test_invalid_uploads(client):
    r = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415
    r = client.post("/predict", files={"file": ("leaf.jpg", b"not really a jpg", "image/jpeg")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "INVALID_IMAGE"
    r = client.post("/predict", files={"file": ("tiny.png", image_bytes((20, 20)), "image/png")})
    assert r.status_code == 422 and "too low" in r.json()["error"]["message"]
    r = client.post("/predict")
    assert r.status_code == 422 and r.json()["error"]["code"] == "VALIDATION_ERROR"


def test_oversized_upload(tmp_path):
    from fastapi.testclient import TestClient
    from app.main import create_app
    from tests.conftest import make_settings
    c = TestClient(create_app(make_settings(tmp_path, max_upload_mb=0.001)))
    r = c.post("/predict", files={"file": ("leaf.png", image_bytes((300, 300)), "image/png")})
    assert r.status_code == 413


def test_models_endpoint(client):
    j = client.get("/models").json()
    assert [m["key"] for m in j["models"]] == ["litecnn", "mobilenetv3", "efficientnetb0"]
    assert not any(m["available"] for m in j["models"]) and "not trained" in j["message"]


def test_select_untrained_model_conflict(client):
    r = client.post("/models/select", json={"model_key": "litecnn"})
    assert r.status_code == 409
    assert client.post("/models/select", json={"model_key": "nope"}).status_code == 422


def test_model_comparison_unavailable(client):
    j = client.get("/model-comparison").json()
    assert j["available"] is False and j["models"] == []


def test_metrics_missing_404(client):
    assert client.get("/models/litecnn/metrics").status_code == 404
    assert client.get("/models/bogus/metrics").status_code == 404


def test_history_empty_and_not_found(client):
    j = client.get("/history").json()
    assert j["total"] == 0 and j["items"] == []
    assert client.get("/history/999").status_code == 404
    assert client.get("/history/0").status_code == 422
    assert client.get("/history/abc").status_code == 422
    assert client.get("/history?limit=1000").status_code == 422
    assert client.get("/stats").json()["total_predictions"] == 0


def test_unknown_route_json_404(client):
    r = client.get("/nope")
    assert r.status_code == 404 and "error" in r.json()


def test_cors_headers(client):
    r = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
    r = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in r.headers
