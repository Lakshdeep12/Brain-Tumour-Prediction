"""
BrainHealth — Production Flask Backend for Brain Tumor MRI Detection
Serves the Bootstrap 5 frontend and exposes JSON inference APIs backed by model.keras.
"""

from __future__ import annotations

import io
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename

# Reduce noisy TensorFlow C++ startup logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# ---------------------------------------------------------------------------
# Configuration & Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

DEFAULT_MODEL_PATH = PROJECT_ROOT / "Model" / "model.keras"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH))).resolve()

# Output index order verified against the labeled sample MRI files.
DEFAULT_CLASS_LABELS = ["Pituitary", "No Tumor", "Meningioma", "Glioma"]
_env_labels = os.environ.get("CLASS_LABELS", "").strip()
CLASS_LABELS = (
    [label.strip() for label in _env_labels.split(",") if label.strip()]
    if _env_labels
    else DEFAULT_CLASS_LABELS
)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "10")) * 1024 * 1024
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "*").strip()
DEFAULT_INPUT_SIZE = (128, 128)  # (width, height) fallback; overridden from loaded model

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("brainhealth")

# ---------------------------------------------------------------------------
# Model Loader (Thread-safe, cross-version compatible)
# ---------------------------------------------------------------------------
_model_lock = threading.Lock()
_predict_lock = threading.Lock()
_model: Any = None
_model_error: str | None = None
_model_input_size: tuple[int, int] = DEFAULT_INPUT_SIZE  # (width, height)


def _load_keras_model(path: Path) -> Any:
    """Load a .keras model using keras 3 (preferred) or tensorflow.keras fallback."""
    try:
        from keras.models import load_model  # type: ignore
    except ImportError:
        from tensorflow.keras.models import load_model  # type: ignore
    return load_model(str(path), compile=False)


def _detect_input_size(model: Any) -> tuple[int, int]:
    """Extract (width, height) from model.input_shape safely."""
    shape = getattr(model, "input_shape", None)
    if isinstance(shape, list) and shape:
        shape = shape[0]
    if shape and len(shape) >= 4:
        height, width = shape[1], shape[2]
        if isinstance(height, int) and isinstance(width, int) and height > 0 and width > 0:
            return (width, height)
    return DEFAULT_INPUT_SIZE


def _detect_output_size(model: Any) -> int | None:
    """Extract the number of model outputs safely."""
    shape = getattr(model, "output_shape", None)
    if isinstance(shape, list) and shape:
        shape = shape[0]
    if shape and len(shape) >= 2 and isinstance(shape[-1], int):
        return shape[-1]
    return None


def get_model() -> tuple[Any | None, str | None]:
    """Return loaded model singleton, loading lazily if not yet initialized."""
    global _model, _model_error, _model_input_size

    if _model is not None:
        return _model, None

    with _model_lock:
        if _model is not None:
            return _model, None

        if not MODEL_PATH.exists():
            _model_error = f"Model file not found at {MODEL_PATH}"
            logger.error(_model_error)
            return None, _model_error

        try:
            start = time.perf_counter()
            loaded = _load_keras_model(MODEL_PATH)
            _model_input_size = _detect_input_size(loaded)
            output_size = _detect_output_size(loaded)
            if output_size is not None and output_size != len(CLASS_LABELS):
                raise ValueError(
                    f"Model has {output_size} outputs but CLASS_LABELS has "
                    f"{len(CLASS_LABELS)} entries."
                )
            _model = loaded
            _model_error = None
            elapsed = (time.perf_counter() - start) * 1000
            logger.info(
                "Loaded model %s (input_size=%sx%s, classes=%s) in %.0f ms",
                MODEL_PATH.name,
                _model_input_size[0],
                _model_input_size[1],
                len(CLASS_LABELS),
                elapsed,
            )
        except Exception as exc:  # pragma: no cover - defensive startup guard
            _model_error = f"Failed to load model: {exc}"
            logger.exception("Error loading Keras model from %s", MODEL_PATH)
            return None, _model_error

    return _model, None


# ---------------------------------------------------------------------------
# Image Validation & Preprocessing
# ---------------------------------------------------------------------------
def is_allowed_filename(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image_bytes(raw_bytes: bytes, target_size: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    """
    Validate and preprocess raw image bytes into a normalized (1, H, W, 3) float32 tensor.
    Returns (input_tensor, (original_width, original_height)).
    """
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    # Step 1: verify file integrity without decoding full pixel buffer
    try:
        with Image.open(io.BytesIO(raw_bytes)) as verifier:
            verifier.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("Invalid or corrupted image file. Please upload a valid PNG, JPG, or WebP scan.") from exc

    # Step 2: decode, honor EXIF orientation, convert to RGB, and resize to model input shape
    resample = getattr(Image, "Resampling", Image).LANCZOS
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        original_size = img.size  # (width, height)
        rgb_img = img.convert("RGB")
        resized = rgb_img.resize(target_size, resample=resample)
        arr = np.asarray(resized, dtype=np.float32) / 255.0

    batch = np.expand_dims(arr, axis=0)
    return batch, original_size


def predict_tumor_bytes(raw_bytes: bytes) -> dict[str, Any]:
    """Run thread-safe 4-class tumor prediction on raw uploaded image bytes."""
    model, err = get_model()
    if model is None:
        raise RuntimeError(err or "Model is unavailable.")

    input_tensor, original_size = preprocess_image_bytes(raw_bytes, _model_input_size)

    start = time.perf_counter()
    with _predict_lock:
        preds = model.predict(input_tensor, verbose=0)
    inference_ms = int(round((time.perf_counter() - start) * 1000))

    raw_probs = np.asarray(preds[0], dtype=np.float64)
    # Guard against numerical quirks so probabilities always form a valid distribution
    raw_probs = np.clip(raw_probs, 0.0, None)
    total = float(raw_probs.sum())
    if total > 0:
        raw_probs = raw_probs / total

    num_classes = min(len(CLASS_LABELS), len(raw_probs))
    probabilities: dict[str, float] = {}
    for idx in range(num_classes):
        probabilities[CLASS_LABELS[idx]] = round(float(raw_probs[idx]) * 100.0, 2)

    predicted_index = int(np.argmax(raw_probs[:num_classes]))
    predicted_label = CLASS_LABELS[predicted_index]
    confidence_pct = round(float(raw_probs[predicted_index]) * 100.0, 2)
    display_prediction = (
        "No Tumor" if predicted_label == "No Tumor" else f"Tumor: {predicted_label}"
    )

    return {
        "prediction": display_prediction,
        "class": predicted_label,
        "confidence": confidence_pct,
        "probabilities": probabilities,
        "input_size": [_model_input_size[0], _model_input_size[1]],
        "original_size": [original_size[0], original_size[1]],
        "inference_ms": inference_ms,
    }


# ---------------------------------------------------------------------------
# Flask App Initialization
# ---------------------------------------------------------------------------
app = Flask(
    __name__,
    static_folder=str(BASE_DIR / "static"),
    static_url_path="/static",
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.config["JSON_SORT_KEYS"] = False


@app.after_request
def add_headers(response: Response) -> Response:
    """Attach security headers and configurable CORS headers for API routes."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")

    if request.path.startswith("/api/") or request.path == "/predict":
        origin = request.headers.get("Origin")
        if CORS_ORIGINS == "*":
            response.headers["Access-Control-Allow-Origin"] = "*"
        elif origin:
            allowed = [o.strip() for o in CORS_ORIGINS.split(",") if o.strip()]
            if origin in allowed:
                response.headers["Access-Control-Allow-Origin"] = origin
                response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Accept"

    return response


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def handle_file_too_large(_err: HTTPException):
    max_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
    return jsonify({"error": f"File exceeds the maximum allowed size of {max_mb} MB."}), 413


@app.errorhandler(404)
def handle_not_found(_err: HTTPException):
    if request.path.startswith("/api/"):
        return jsonify({"error": "API endpoint not found."}), 404
    return send_from_directory(str(BASE_DIR), "index.html"), 404


@app.errorhandler(500)
def handle_server_error(err: Exception):
    logger.exception("Unhandled server error: %s", err)
    return jsonify({"error": "An unexpected server error occurred. Please try again."}), 500


# ---------------------------------------------------------------------------
# Frontend Asset Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def serve_index():
    return send_from_directory(str(BASE_DIR), "index.html")


@app.route("/css/<path:filename>", methods=["GET"])
def serve_css(filename: str):
    return send_from_directory(str(BASE_DIR / "css"), filename)


@app.route("/jss/<path:filename>", methods=["GET"])
def serve_js(filename: str):
    return send_from_directory(str(BASE_DIR / "jss"), filename)


@app.route("/favicon.ico", methods=["GET"])
def serve_favicon():
    return ("", 204)


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------
@app.route("/api/health", methods=["GET", "OPTIONS"])
def api_health():
    if request.method == "OPTIONS":
        return ("", 204)

    model, err = get_model()
    loaded = model is not None
    status_code = 200 if loaded else 503

    return (
        jsonify(
            {
                "status": "ok" if loaded else "degraded",
                "model_loaded": loaded,
                "model_name": MODEL_PATH.name,
                "input_size": [_model_input_size[0], _model_input_size[1]],
                "classes": CLASS_LABELS,
                "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
                "error": err,
            }
        ),
        status_code,
    )


def _handle_prediction_request():
    if "file" not in request.files:
        return jsonify({"error": "No file field found in request. Send multipart/form-data with key 'file'."}), 400

    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"error": "No file selected. Please choose an MRI image."}), 400

    safe_name = secure_filename(file.filename) or "scan.jpg"
    if not is_allowed_filename(safe_name):
        return (
            jsonify(
                {
                    "error": "Unsupported file format. Please upload a PNG, JPG/JPEG, or WebP image."
                }
            ),
            400,
        )

    raw_bytes = file.read()
    try:
        result = predict_tumor_bytes(raw_bytes)
        result["filename"] = safe_name
        return jsonify(result), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception:
        logger.exception("Prediction failed for file=%s", safe_name)
        return jsonify({"error": "Failed to process the MRI scan on the server."}), 500


@app.route("/api/predict", methods=["POST", "OPTIONS"])
@app.route("/predict", methods=["POST", "OPTIONS"])
@app.route("/", methods=["POST"])
def api_predict():
    if request.method == "OPTIONS":
        return ("", 204)
    return _handle_prediction_request()


@app.route("/api/support", methods=["POST", "OPTIONS"])
def api_support():
    if request.method == "OPTIONS":
        return ("", 204)

    payload = request.get_json(silent=True) or {}
    name = str(payload.get("name", "")).strip()
    email = str(payload.get("email", "")).strip()
    topic = str(payload.get("topic", "")).strip()
    message = str(payload.get("message", "")).strip()

    if len(name) < 2:
        return jsonify({"error": "Please enter your full name."}), 400
    if not EMAIL_REGEX.match(email):
        return jsonify({"error": "Please provide a valid email address."}), 400
    if not topic:
        return jsonify({"error": "Please select an inquiry topic."}), 400
    if len(message) < 10:
        return jsonify({"error": "Message must be at least 10 characters long."}), 400

    # Log inquiry cleanly without storing sensitive data in plaintext files
    logger.info("Support inquiry received | topic=%s | name=%s | email=%s", topic, name, email)
    return (
        jsonify(
            {
                "status": "received",
                "message": "Your technical inquiry has been received by the server.",
            }
        ),
        200,
    )


# Warm up model at import time when not explicitly disabled (ideal for Gunicorn / Waitress)
if os.environ.get("SKIP_MODEL_WARMUP", "0") != "1":
    get_model()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"

    logger.info("Starting BrainHealth server on http://%s:%s (debug=%s)", host, port, debug)
    app.run(host=host, port=port, debug=debug, threaded=True)
