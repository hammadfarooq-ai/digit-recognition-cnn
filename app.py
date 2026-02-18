"""
Flask backend for Handwritten Digit Recognition (web interface).

Endpoints:
- GET  /           : Serve the web UI (draw/upload digit, view prediction).
- POST /api/predict : Predict digit from uploaded image or base64 canvas image.
- GET  /api/recent  : Return recent prediction logs from database.
- GET  /api/health  : Health check (model loaded or not).
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

# Ensure we can import src when running from project root
import sys
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src import config
from src import db as db_module
from src import inference

app = Flask(
    __name__,
    static_folder="static",
    template_folder="templates",
)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024  # 4 MB max upload


def _image_from_request() -> np.ndarray | None:
    """
    Get a BGR image from the request.
    Supports:
    - multipart file: key "image"
    - JSON body: { "image_base64": "..." } (e.g. canvas data URL or raw base64)
    """
    # 1) Uploaded file
    if "image" in request.files:
        f = request.files["image"]
        if f and f.filename:
            data = f.read()
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return img

    # 2) Base64 in JSON (e.g. from canvas)
    if request.is_json:
        body = request.get_json(silent=True) or {}
        b64 = body.get("image_base64")
        if b64:
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            raw = base64.b64decode(b64)
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return img

    return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    """Return whether the model is available."""
    return jsonify({
        "model_loaded": inference.model_exists(),
        "message": "Model is ready" if inference.model_exists() else "Train the model first: python -m src.train",
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    """Predict digit from image (upload or base64). Returns JSON with digit, confidence, probabilities."""
    img = _image_from_request()
    if img is None:
        return jsonify({"error": "No image provided. Send multipart 'image' or JSON 'image_base64'."}), 400

    if not inference.model_exists():
        return jsonify({
            "error": "Model not trained. Run: python -m src.train",
            "model_loaded": False,
        }), 503

    try:
        digit, confidence, probs = inference.predict_digit_from_image_array(img, source="web")
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({
        "digit": int(digit),
        "confidence": float(confidence),
        "probabilities": [float(p) for p in probs],
    })


@app.route("/api/recent")
def recent():
    """Return recent prediction logs from the database."""
    limit = request.args.get("limit", default=50, type=int)
    limit = min(max(1, limit), 200)
    rows = db_module.fetch_recent_predictions(limit=limit)
    return jsonify({"predictions": rows})


if __name__ == "__main__":
    config.ensure_directories()
    app.run(host="0.0.0.0", port=5000, debug=True)
