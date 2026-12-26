"""End-to-end API tests with a randomly initialised LiteCNN (checks plumbing, NOT accuracy)."""
import json

from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import image_bytes, make_settings


def _post(client, path="/predict", **data):
    return client.post(path, files={"file": ("leaf.png", image_bytes((300, 260)), "image/png")}, data=data)


def test_model_available_and_loaded(model_client):
    assert model_client.get("/health").json()["model_ready"] is True
    models = {m["key"]: m for m in model_client.get("/models").json()["models"]}
    assert models["litecnn"]["available"] and models["litecnn"]["selected"] and models["litecnn"]["parameters"] > 0
    assert not models["mobilenetv3"]["available"]
    assert model_client.get("/classes").json()["trained"] is True
    classes = model_client.get("/classes?model_key=litecnn").json()
    assert classes["trained"] is True
    assert [item["key"] for item in classes["classes"]] == [
        "bacterial_leaf_blight", "blast", "brown_spot", "healthy", "leaf_smut", "sheath_blight", "tungro",
    ]


def test_predict_schema_and_top3(model_client):
    r = _post(model_client)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["model"] == "RiceLeaf-LiteCNN" and j["model_key"] == "litecnn"
    top = j["top_predictions"]
    assert len(top) == 3 and top[0]["confidence"] == j["confidence"]
    assert [t["confidence"] for t in top] == sorted((t["confidence"] for t in top), reverse=True)
    assert sum(t["confidence"] for t in top) <= 100.01
    assert all("class" in t and "key" in t for t in top)
    assert j["confidence_level"] in {"high", "moderate", "low"} and j["confidence_message"]
    assert j["disease_info"]["symptoms"] and j["id"] == 1 and j["history_saved"] is True
    assert j["gradcam_image_base64"] is None  # /predict does not compute Grad-CAM
    assert "not a professional" in j["disclaimer"]


def test_explain_returns_gradcam(model_client):
    j = _post(model_client, "/predict/explain").json()
    assert j["gradcam_available"] is True and j["gradcam_image_base64"].startswith("data:image/")
    assert "contributed strongly" in j["explanation"]
    img = model_client.get(j["gradcam_image_url"])
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert model_client.get(j["original_image_url"]).status_code == 200


def test_history_roundtrip(model_client):
    first = _post(model_client, "/predict/explain").json()
    _post(model_client)
    hist = model_client.get("/history").json()
    assert hist["total"] == 2 and hist["items"][0]["id"] == 2  # newest first
    detail = model_client.get(f"/history/{first['id']}").json()
    assert detail["predicted_class"] == first["predicted_class"] and detail["gradcam_image_url"]
    assert detail["top_predictions"][0]["class"] == first["top_predictions"][0]["class"]
    stats = model_client.get("/stats").json()
    assert stats["total_predictions"] == 2 and stats["most_frequent_disease"]


def test_uploaded_filename_never_used_on_disk(model_client, tmp_path):
    r = model_client.post("/predict", files={"file": ("../../evil name.png", image_bytes(), "image/png")})
    assert r.status_code == 200 and r.json()["filename"] == "evil_name.png"
    assert "evil" not in r.json()["original_image_url"]


def test_unknown_or_untrained_model_requested(model_client):
    assert _post(model_client, model="nonsense").status_code == 400
    r = _post(model_client, model="efficientnetb0")
    assert r.status_code == 503 and "not trained" in r.json()["error"]["message"]


def test_select_model_persists(model_client):
    r = model_client.post("/models/select", json={"model_key": "litecnn"})
    assert r.status_code == 200 and r.json()["selected_model"] == "litecnn"


def test_model_without_full_healthy_taxonomy_is_not_selectable(tmp_path):
    models_dir = tmp_path / "saved_models"
    for key, classes in {
        "litecnn": ["bacterial_leaf_blight", "blast", "brown_spot", "sheath_blight", "tungro"],
        "mobilenetv3": ["bacterial_leaf_blight", "blast", "brown_spot", "healthy", "leaf_smut",
                        "sheath_blight", "tungro"],
    }.items():
        folder = models_dir / key
        folder.mkdir(parents=True)
        (folder / "model.keras").write_bytes(b"model")
        (folder / "metadata.json").write_text(json.dumps({"class_names": classes}))

    settings = make_settings(tmp_path, saved_models_dir=models_dir)
    settings.state_file.write_text(json.dumps({"selected_model": "litecnn"}))
    client = TestClient(create_app(settings))

    models = client.get("/models").json()
    assert models["selected_model"] == "mobilenetv3"
    assert models["models"][0]["available"] is False
    response = client.post("/models/select", json={"model_key": "litecnn"})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "MODEL_UNSUPPORTED"
    assert "healthy leaves" in response.json()["error"]["message"]


def test_confidence_thresholds_configurable(tmp_path, untrained_model_dir):
    low = TestClient(create_app(make_settings(tmp_path / "a", saved_models_dir=untrained_model_dir,
                                              confidence_high=0.99, confidence_medium=0.98)))
    j = _post(low).json()
    assert j["confidence_level"] == "low" and "uncertain" in j["confidence_message"]
    high = TestClient(create_app(make_settings(tmp_path / "b", saved_models_dir=untrained_model_dir,
                                               confidence_high=0.0, confidence_medium=0.0)))
    assert _post(high).json()["confidence_level"] == "high"


def test_gradcam_failure_does_not_break_prediction(model_client, monkeypatch):
    from app.services import gradcam_service

    def boom(*a, **k):
        raise RuntimeError("synthetic failure")
    monkeypatch.setattr(gradcam_service.GradCamExplainer, "heatmap", boom)
    r = _post(model_client, "/predict/explain")
    assert r.status_code == 200
    j = r.json()
    assert j["gradcam_available"] is False and j["gradcam_image_base64"] is None
    assert any("Grad-CAM" in w for w in j["warnings"]) and "Traceback" not in r.text


def test_corrupt_model_file_gives_friendly_error(tmp_path, untrained_model_dir):
    import shutil
    broken = tmp_path / "saved_models"
    shutil.copytree(untrained_model_dir, broken)
    (broken / "litecnn" / "model.keras").write_bytes(b"garbage")
    c = TestClient(create_app(make_settings(tmp_path, saved_models_dir=broken)))
    r = _post(c)
    assert r.status_code == 503 and r.json()["error"]["code"] == "MODEL_LOAD_FAILED"


def test_database_unavailable_does_not_crash(tmp_path, untrained_model_dir):
    blocker = tmp_path / "blocked"
    blocker.write_text("i am a file, not a folder")
    c = TestClient(create_app(make_settings(tmp_path, saved_models_dir=untrained_model_dir,
                                            database_path=blocker / "db.sqlite")))
    assert c.get("/health").json()["database"] == "unavailable"
    r = _post(c)
    assert r.status_code == 200 and r.json()["history_saved"] is False and r.json()["id"] is None
    assert c.get("/history").status_code == 503


def test_comparison_and_metrics_files_are_served(tmp_path, untrained_model_dir):
    s = make_settings(tmp_path, saved_models_dir=untrained_model_dir)
    (s.outputs_dir / "litecnn").mkdir(parents=True)
    (s.outputs_dir / "litecnn" / "metrics.json").write_text(json.dumps({"model_key": "litecnn", "test": {"accuracy": 0.5}}))
    (s.outputs_dir / "model_comparison.json").write_text(json.dumps(
        {"metric": "test_f1_macro", "best_model_key": "litecnn", "best_model_name": "RiceLeaf-LiteCNN",
         "models": [{"model_key": "litecnn", "model_name": "RiceLeaf-LiteCNN", "test_accuracy": 0.5}]}))
    c = TestClient(create_app(s))
    comp = c.get("/model-comparison").json()
    assert comp["available"] and comp["best_model_key"] == "litecnn" and comp["models"][0]["test_accuracy"] == 0.5
    assert c.get("/models/litecnn/metrics").json()["test"]["accuracy"] == 0.5
