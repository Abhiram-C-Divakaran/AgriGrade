from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .analyzer import (
    InvalidImageError,
    InvalidInferenceOutputError,
    ProduceDetectionError,
    analyze_image,
    initialize_models,
    model_status,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    status = initialize_models()
    logger.info(
        "AgriGrade Apple ML startup: ready=%s device=%s missing_files=%s missing_deps=%s",
        status["ready"],
        status["device"],
        status["missing_files"],
        status["missing_dependencies"],
    )
    yield


app = FastAPI(title="AgriGrade Apple ML API", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
MAX_BYTES = 10 * 1024 * 1024


def _health_message(models: dict) -> str:
    if models.get("ready"):
        return "Trained Apple ML service is ready."

    freshness_ok = bool(models.get("freshness_model_loaded"))
    defect_ok = bool(models.get("defect_model_loaded"))
    partial_prefix = ""
    if freshness_ok != defect_ok:
        loaded_name = "freshness model" if freshness_ok else "defect segmentation model"
        missing_name = "defect segmentation model" if freshness_ok else "freshness model"
        partial_prefix = f"Partially loaded ({loaded_name} loaded, {missing_name} unavailable). "

    missing_files = models.get("missing_files") or []
    missing_deps = models.get("missing_dependencies") or []
    if missing_files:
        return f"{partial_prefix}Missing model weight file(s): {', '.join(missing_files)}."
    if missing_deps:
        return f"{partial_prefix}Missing ML dependencies: {', '.join(missing_deps)}."
    if models.get("errors"):
        return f"{partial_prefix}Model weights failed to load. Check Python ML service logs."
    return f"{partial_prefix}ML models are not ready."


def _health_response():
    models = model_status()
    payload = {
        "status": "ok" if models["ready"] else "degraded",
        "service": "AgriGrade Apple ML",
        "ai_ready": models["ready"],
        "supported_produce": models.get("supported_produce", ["apple"]),
        "message": _health_message(models),
        "models": models,
    }
    return JSONResponse(content=payload, status_code=200 if models["ready"] else 503)


@app.get("/health")
def health():
    return _health_response()


@app.get("/api/health")
def api_health():
    return _health_response()


@app.post("/api/analyze")
async def analyze(
    image: UploadFile = File(...),
    produce_type: str = Form(...),
):
    content_type = (image.content_type or "").strip().lower()
    if content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image format. Use JPG, PNG, or WEBP.",
        )

    cleaned_produce = produce_type.strip()
    if not cleaned_produce:
        raise HTTPException(status_code=400, detail="Produce type is required.")

    contents = await image.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    if len(contents) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB size limit.")

    try:
        result = analyze_image(contents, cleaned_produce)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProduceDetectionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except InvalidInferenceOutputError:
        logger.exception("ML model produced invalid inference output")
        raise HTTPException(
            status_code=502,
            detail="The ML model returned an invalid inference output. Please retry with a clearer image.",
        )
    except Exception as exc:
        logger.exception("Unhandled error during ML image analysis")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while analyzing the image.",
        ) from exc

    if not result.get("success"):
        error = result.get("error")
        if error == "MODEL_NOT_AVAILABLE":
            raise HTTPException(status_code=503, detail=result["message"])
        if error == "UNSUPPORTED_PRODUCE":
            raise HTTPException(status_code=422, detail=result["message"])
        if error == "INVALID_PRODUCE":
            raise HTTPException(status_code=400, detail=result["message"])
        raise HTTPException(
            status_code=500,
            detail=result.get("message", "Analysis failed."),
        )

    return result
