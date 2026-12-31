'''
HTTP python service 

POST /predict       must send img as image: x.ext with multipart/form-data 
                    header X-API-Key
    200 -> { detected, confidence, mask_png_base64 | null, heatmap_png_base64 | null, model_version, is_demo, details }

GET /health
    Checks server is up and running
'''
from __future__ import annotations

import base64
import hmac
import io
import os
import threading
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from inference import Predictor, heatmap_to_rgba, mask_to_rgba

# Our max file size is 10MB
DEFAULT_MAX_BYTES = 10 * 1024 * 1024

# helper to convert PIL image into Base64-encoded PNG string which is useful for sending images through the API
def _png_b64(img: Image.Image) -> str:
    # this is a temp buffer that exists in memory 
    buf = io.BytesIO()
    # saves our image to the mem buf using a PNG format
    img.save(buf, format="PNG")
    # converts the image to b64, getValue gets or png data stored in the buf, then encode makes it b64, then decode turns it into a reg python string
    return base64.b64encode(buf.getvalue()).decode("ascii")

# creates the FastAPI backend server so we can communicate with the web app
def create_app(predictor: Predictor, api_key: str | None, max_bytes: int = DEFAULT_MAX_BYTES) -> FastAPI:
    # creates the api application, all the url stuff just disables documentation stuff except for the openAPI one which disables the schema endpoint
    app = FastAPI(title="Valdez polyp inference", docs_url=None, redoc_url= None, openapi_url=None)
    # we are going to do one prediction at a time cuz idk if this is gonna cost money or not and im not trying to run the card
    lock = threading.Lock() 

    # .middleware means it runs this code before the request reaches the endpoint
    @app.middleware("http")
    # protects our api routes by checking for the api key
    async def guard(request, call_next):
        # only for the predict route, idrc about the health route since it doesnt do much
        if request.url.path == "/predict":
            # Im going to try to make it so you need an api key for our python service so this just checks for that
            if api_key is not None:
                supplied = request.headers.get("x-api-key", "")
                if not hmac.compare_digest(supplied.encode(), api_key.encode()):
                    return JSONResponse({"error": "Unauthorized"}, status_code=401)
            length = request.headers.get("content-length", "")
            # rejects any requests that are too large
            if length.isdigit() and int(length) > max_bytes + 64 * 1024:
                return JSONResponse({"error": "Image is too large"}, status_code=413)
        return await call_next(request)

    # GET /health
    @app.get("/health")
    # just a endpoint to check the server is working
    def health():
        return {"status": "ok", "model_version": predictor.version, "is_demo": predictor.is_demo, "img_size": predictor.img_size, "temperature": predictor.temperature}

    # POST /predict
    @app.post("/predict")
    # accepts an uploaded image and predicts what it is. File(...) is for FastAPI so it knows the image is a required file upload
    def predict(image: UploadFile = File(...)):
        # +1 max_bytes so that if the image is too big it can see that without overloading it
        data = image.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            return JSONResponse({"error": "Image is too large"}, status_code=413)
        # validates the image, if the image cant be opened (interpreted as bytes) then you get an error
        try:
            pil = Image.open(io.BytesIO(data))
            pil.load()
        except Exception:
            return JSONResponse({"error": "That is not a readable image"}, status_code=400)

        try:
            # ensures only one request uses the model at a time
            with lock:
                # sends the image through the prediction pipeline
                pred = predictor.predict(pil)
        except ValueError as err:
            return JSONResponse({"error": str(err)}, status_code=400)

        return {
            "detected": pred.detected,
            "confidence": round(pred.confidence, 6),
            "mask_png_base64": _png_b64(mask_to_rgba(pred.mask)) if pred.detected else None,
            "heatmap_png_base64": _png_b64(heatmap_to_rgba(pred.heatmap)) if pred.heatmap is not None else None,
            "model_version": predictor.version,
            "is_demo": predictor.is_demo,
            "details": pred.details
        }    

    return app

# helper fucntion to check if an env variable represents a true value
def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}

# configures the FastAPI app using the config values from the env variables so we dont need to pass it through cli
def create_app_from_env() -> FastAPI:
    api_key = os.environ.get("INFERENCE_API_KEY") or None
    # if theres no api key and its not set to let us bypass it then dont start it
    if api_key is None and not _truthy("INFERENCE_ALLOW_NO_KEY"):
        raise RuntimeError("Set INFERENCE_API_KEY (or INFERENCE_ALLOW_NO_KEY=true for local dev only)")

    device = os.environ.get("DEVICE", "cpu")
    extra = {}
    if os.environ.get("MIN_POLYP_AREA_FRAC"):
        extra["min_area_frac"] = float(os.environ["MIN_POLYP_AREA_FRAC"])
    if os.environ.get("CAM_LAYER"):
        extra["cam_layer"] = os.environ["CAM_LAYER"]
    if os.environ.get("HEATMAP_METHOD"):
        extra["heatmap_method"] = os.environ["HEATMAP_METHOD"]

    model_path = os.environ.get("MODEL_PATH")
    if model_path:
        temperature = float(os.environ["TEMPERATURE"]) if os.environ.get("TEMPERATURE") else None
        predictor = Predictor.from_checkpoint(Path(model_path), device=device, temperature=temperature, **extra)
    elif _truthy("ALLOW_UNTRAINED_DEMO"):
        predictor = Predictor.untrained_demo(device=device, **extra)
    else:
        raise RuntimeError("Set MODEL_PATH to a trained best.pt (or ALLOW_UNTRAINED_DEMO=true to test the wiring)")

    # one throwaway prediction so the first actual request isnt slow
    predictor.predict(Image.new("RGB", (predictor.img_size, predictor.img_size)))

    max_mb = float(os.environ.get("MAX_UPLOAD_MB", "10"))
    return create_app(predictor, api_key, int(max_mb * 1024 * 1024))