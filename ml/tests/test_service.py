import base64
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch 
from fastapi.testclient import TestClient
from PIL import Image

# lets us also look in the ml directory so it can find the files in there
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference import Predictor
from make_fake_data import make_dataset
from service.app import create_app, create_app_from_env
import train as train_module

KEY = "test-secret-key"

# creates a fake png img and returns its raw bytes
def png_bytes(w=120, h=80, seed=0) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray((rng.random((h, w, 3)) * 255).astype("uint8")).save(buf, format="PNG")
    return buf.getvalue()

# creates a predictor that produces predictable results
def forced(bias):
    p = Predictor.untrained_demo(img_size=64)
    with torch.no_grad():
        p.model.head.weight.fill_(0.01)
        p.model.head.bias.fill_(bias)
    return p

# sends an image to the /preidct endpoint 
def post(client, data, key=KEY, name="x.png"):
    headers = {"X-API-Key": key} if key else {}
    # sends a HTTP POST request, the files part is just how you upload the image as a multipart form file
    return client.post("/predict", files={"image": (name, data, "image/png")}, headers=headers)

# convers a b64 encoded image back into a PIL image
def decode(b64):
    # io.BytesIO wraps the bytes in an in memory file like object
    return Image.open(io.BytesIO(base64.b64decode(b64)))

@pytest.fixture(scope="module")
# creates a test client connect to the FastAPI app using a predictor that should always detect a polyp
def client():
    return TestClient(create_app(forced(10), KEY))

@pytest.fixture(scope="module")
# creates another test client but with a predictor that should never detect a polyp
def negative_client():
    return TestClient(create_app(forced(-10), KEY))

# tests thatthe healt endpoint works without an API key
def test_health_needs_no_key_and_reveals_little(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert set(r.json()) == {"status", "model_version", "is_demo", "img_size", "temperature"}
    assert r.json()["is_demo"] is True

# tests that auto documentation endpoints are disabled 
def test_docs_and_openapi_are_not_exposed(client):
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404

# tests that /predict rejects any requests without the correct API key
def test_predict_requires_the_right_key(client):
    assert post(client, png_bytes(), key=None).status_code == 401
    assert post(client, png_bytes(), key="wrong").status_code == 401
    assert post(client, png_bytes(), key=KEY[:-1]).status_code == 401
    assert post(client, png_bytes()).status_code == 200

# tests that an unauthenticated request gets rejected before the API processes the oversized upload
def test_unauthenticated_oversize_is_rejected_before_reading_the_body():
    # client with a max upload of 1000 bytes
    c = TestClient(create_app(forced(10), KEY, max_bytes=1000))
   # b"x" * 5000 creates 5000 bytes of data which should get rejected
    assert post(c, b"x" * 5000, key=None).status_code == 401  

# test the a successful prediction returns all the expected info
def test_response_for_a_detection_matches_the_contract(client):
    r = post(client, png_bytes(w=150, h=70))
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"detected", "confidence", "mask_png_base64", "heatmap_png_base64", "model_version", "is_demo", "details"}
    assert body["detected"] is True and 0.999 < body["confidence"] <= 1
    assert body["model_version"] == "untrained-random-demo" and body["is_demo"] is True
    mask, heat = decode(body["mask_png_base64"]), decode(body["heatmap_png_base64"])
     # same size as the uploaded image, so overlays line up
    assert mask.size == heat.size == (150, 70) 
    assert mask.mode == heat.mode == "RGBA"
    assert set(np.unique(np.asarray(mask)[..., 3])) <= {0, 255}

# tests that the API doesnt return an overlay or heatmaap with no detection
def test_no_detection_returns_no_overlays(negative_client):
    body = post(negative_client, png_bytes()).json()
    assert body["detected"] is False and body["confidence"] > 0.999
    assert body["mask_png_base64"] is None and body["heatmap_png_base64"] is None

# tests that invalid uploads get an error instead of crashing
def test_bad_uploads_get_clean_errors(client):
    # b means bytes instead of a reg text string so its raw binary data, not text
    assert post(client, b"this is not an image").status_code == 400
    assert post(client, b"").status_code == 400
    assert client.post("/predict", headers={"X-API-Key": KEY}).status_code == 422  # no file field at all

# tests that the API rejects files larger than the upload limit
def test_too_large_upload_is_413():
    c = TestClient(create_app(forced(10), KEY, max_bytes=2000))
    assert post(c, png_bytes(w=200, h=200)).status_code == 413

# tests that multiple requests can be sent at the same time without crashing or producing any inconsistent results
def test_concurrent_requests_all_succeed_and_agree(client):
    data = png_bytes(seed=9)
    with ThreadPoolExecutor(4) as pool:
        # creates 8 tasks, each sends the same image to the api, and we collect all eight results in a list
        results = list(pool.map(lambda _: post(client, data), range(8)))
    assert all(r.status_code == 200 for r in results)
    assert len({r.json()["confidence"] for r in results}) == 1

# test the api doesnt included the uploaded image contents in its err response
def test_error_responses_never_echo_image_data(client):
    r = post(client, b"SECRET-PIXELS-NOT-AN-IMAGE")
    assert "SECRET" not in r.text

@pytest.fixture
# clears the env variables that could affect the service before each test, monkeypatch lets us change env variables temporaily 
def clean_env(monkeypatch):
    for k in ("MODEL_PATH", "INFERENCE_API_KEY", "INFERENCE_ALLOW_NO_KEY", "ALLOW_UNTRAINED_DEMO", "TEMPERATURE", "MIN_POLYP_AREA_FRAC", "MAX_UPLOAD_MB", "DEVICE"):
        # removes each variable from the environment 
        monkeypatch.delenv(k, raising=False)
    return monkeypatch

# tests that the app wont start if theres no configured api key
def test_refuses_to_start_without_a_key(clean_env):
    clean_env.setenv("ALLOW_UNTRAINED_DEMO", "true")
    with pytest.raises(RuntimeError, match="INFERENCE_API_KEY"):
        create_app_from_env()

# tests that the app wont start if theres no trained model and its not in demo mode
def test_refuses_to_start_without_a_model(clean_env):
    clean_env.setenv("INFERENCE_API_KEY", KEY)
    with pytest.raises(RuntimeError, match="MODEL_PATH"):
        create_app_from_env()

# tests that cam layer and heatmap can be configured through env variables and that the api starts and processes an img with those settings
def test_cam_layer_can_be_set_from_env(clean_env):
    clean_env.setenv("INFERENCE_ALLOW_NO_KEY", "true")
    clean_env.setenv("ALLOW_UNTRAINED_DEMO", "true")
    clean_env.setenv("CAM_LAYER", "stem")
    clean_env.setenv("HEATMAP_METHOD", "gradcam")
    c = TestClient(create_app_from_env())
    assert c.get("/health").status_code == 200
    # the stem layer and Grad-CAM both work end to end
    assert post(c, png_bytes(), key=None).status_code == 200

# tests that providing an unsupported heatmap method through env causes application startup to fail
def test_bad_heatmap_method_from_env_stops_startup(clean_env):
    clean_env.setenv("INFERENCE_ALLOW_NO_KEY", "true")
    clean_env.setenv("ALLOW_UNTRAINED_DEMO", "true")
    clean_env.setenv("HEATMAP_METHOD", "magic")
    with pytest.raises(ValueError, match="heatmap_method"):
        create_app_from_env()

# tests that the app can run in demo mode without a model or key
def test_demo_mode_and_dev_no_key_mode(clean_env):
    clean_env.setenv("INFERENCE_ALLOW_NO_KEY", "true")
    clean_env.setenv("ALLOW_UNTRAINED_DEMO", "true")
    c = TestClient(create_app_from_env())
    assert c.get("/health").json()["is_demo"] is True
    assert post(c, png_bytes(), key=None).status_code == 200

# tests that the complete startup process works with a trained checkpoint
def test_loads_a_trained_checkpoint_from_env(clean_env, tmp_path):
    make_dataset(tmp_path / "data", "synthetic", n=16, size=64, seed=7)
    out = train_module.main(["--train-on", "synthetic", "--data-root", str(tmp_path / "data"), "--out-root", str(tmp_path / "w"), "--splits-dir", str(tmp_path / "s"), "--no-pretrained", "--img-size", "64", "--batch-size", "4", "--epochs", "1", "--workers", "0", "--device", "cpu", "--run-name", "envrun"])
    clean_env.setenv("INFERENCE_API_KEY", KEY)
    clean_env.setenv("MODEL_PATH", str(Path(out["run_dir"]) / "best.pt"))
    clean_env.setenv("TEMPERATURE", "2.0")
    c = TestClient(create_app_from_env())
    health = c.get("/health").json()
    assert health["is_demo"] is False and health["temperature"] == 2.0 and health["img_size"] == 64
    assert health["model_version"].startswith("unet-resnet18-synthetic")
    assert post(c, png_bytes()).status_code == 200