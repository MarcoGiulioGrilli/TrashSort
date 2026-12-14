"""TrashSort backend REST API (FastAPI).

Components (Milestone 1, Section 1.3): backend REST API, inference service, rules module,
feedback and monitoring store. The web client is served from /static.
"""
import json
import logging
import os
import secrets
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .inference import CLASSES, Classifier
from .storage import Store

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT.parent / "model" / "trashsort_mobilenetv2.tflite"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0")
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT.parent / "data"))
MAPPING_PATH = Path(os.getenv("MAPPING_PATH", DATA_DIR / "containers.json"))
THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.6"))      # FR4
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "trashsort-admin")
MAX_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg": "jpg", "image/png": "png"}         # FR1

log = logging.getLogger("trashsort")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI(title="TrashSort API", version=MODEL_VERSION)
DATA_DIR.mkdir(parents=True, exist_ok=True)
store = Store(DATA_DIR)

# the container mapping is configuration (FR6): a writable copy lives in the data volume
if not MAPPING_PATH.exists():
    MAPPING_PATH.write_text((ROOT / "config" / "containers.json").read_text())

try:
    classifier = Classifier(MODEL_PATH)
    log.info("Model %s loaded from %s", MODEL_VERSION, MODEL_PATH)
except Exception as exc:  # NFR4: the API stays up and answers with a clear error
    classifier = None
    log.error("Model could not be loaded: %s", exc)


def load_mapping() -> dict:
    return json.loads(MAPPING_PATH.read_text())


def check_admin(token):
    if not token or not secrets.compare_digest(token, ADMIN_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid admin token.")


# ------------------------------------------------------------------ citizen endpoints
@app.get("/api/health")
def health():
    return {"status": "ok" if classifier else "degraded", "model_loaded": classifier is not None,
            "model_version": MODEL_VERSION, "confidence_threshold": THRESHOLD}


@app.get("/api/municipalities")
def municipalities():
    m = load_mapping()
    return {"default": m["default_municipality"], "municipalities": sorted(m["municipalities"])}


@app.post("/api/predict")
async def predict(image: UploadFile = File(...), municipality: str = Form(None)):
    if classifier is None:
        raise HTTPException(status_code=503, detail="The classification service is not available right now. Please try again later.")
    if image.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Please upload a JPEG or PNG image.")
    data = await image.read()
    if not data or len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="The image must be smaller than 10 MB.")
    mapping = load_mapping()
    municipality = municipality or mapping["default_municipality"]
    if municipality not in mapping["municipalities"]:
        raise HTTPException(status_code=400, detail=f"Unknown municipality '{municipality}'.")
    try:
        result = classifier.predict(data)
    except Exception:
        raise HTTPException(status_code=422, detail="The file could not be read as an image.")
    top = result["top"][0]
    unsure = top["probability"] < THRESHOLD
    rules = mapping["municipalities"][municipality]
    pid = store.log_prediction(MODEL_VERSION, municipality, result, unsure)   # NFR6: model version logged
    return {
        "prediction_id": pid,
        "model_version": MODEL_VERSION,
        "municipality": municipality,
        "predicted_class": top["class"],
        "confidence": top["probability"],
        "unsure": unsure,
        "threshold": THRESHOLD,
        "container": rules[top["class"]],
        "alternatives": [dict(t, container=rules[t["class"]]) for t in result["top"]] if unsure else [],
        "probabilities": result["probabilities"],
        "inference_ms": result["inference_ms"],
    }


@app.post("/api/feedback")
async def feedback(prediction_id: str = Form(...), correct_class: str = Form(...),
                   consent: bool = Form(False), image: UploadFile | None = File(None)):
    if correct_class not in CLASSES:
        raise HTTPException(status_code=400, detail="Unknown class.")
    if not store.prediction_exists(prediction_id):
        raise HTTPException(status_code=404, detail="Unknown prediction.")
    data, ext = None, "jpg"
    if consent and image is not None:                                       # NFR5: stored only with consent
        data = await image.read()
        ext = ALLOWED_TYPES.get(image.content_type, "jpg")
    ok = store.log_feedback(prediction_id, correct_class, consent, data, ext)
    return {"stored": True, "prediction_was_correct": bool(ok), "image_stored": bool(consent and data)}


# ------------------------------------------------------------------ administrator endpoints
class Mapping(BaseModel):
    default_municipality: str
    municipalities: dict


@app.get("/api/admin/stats")
def admin_stats(x_admin_token: str | None = Header(None)):
    check_admin(x_admin_token)
    return store.stats()


@app.get("/api/admin/mapping")
def get_mapping(x_admin_token: str | None = Header(None)):
    check_admin(x_admin_token)
    return load_mapping()


@app.put("/api/admin/mapping")
def put_mapping(mapping: Mapping, x_admin_token: str | None = Header(None)):
    check_admin(x_admin_token)
    if mapping.default_municipality not in mapping.municipalities:
        raise HTTPException(status_code=400, detail="The default municipality must be in the list.")
    for name, rules in mapping.municipalities.items():
        missing = set(CLASSES) - set(rules)
        if missing:
            raise HTTPException(status_code=400, detail=f"{name}: missing classes {sorted(missing)}.")
        for c in CLASSES:
            if not {"container", "color", "explanation"} <= set(rules[c]):
                raise HTTPException(status_code=400, detail=f"{name}/{c}: needs container, color and explanation.")
    MAPPING_PATH.write_text(json.dumps(mapping.model_dump(), indent=2, ensure_ascii=False))
    return {"saved": True}


# ------------------------------------------------------------------ web client
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
SAMPLES_DIR = Path(os.getenv("SAMPLES_DIR", ROOT.parent / "samples"))
if SAMPLES_DIR.is_dir():
    app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")


@app.get("/api/samples")
def samples():
    """Test photos from the TrashNet test split, for demos on computers without a camera."""
    if not SAMPLES_DIR.is_dir():
        return {"samples": []}
    return {"samples": [f"/samples/{p.name}" for p in sorted(SAMPLES_DIR.glob("*.jpg"))]}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/admin", include_in_schema=False)
def admin():
    return FileResponse(ROOT / "static" / "admin.html")
