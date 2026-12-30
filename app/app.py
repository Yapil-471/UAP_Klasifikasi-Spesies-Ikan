"""Server Flask: halaman utama, API prediksi, dan berkas laporan evaluasi."""
import base64
import io
import json
from functools import lru_cache
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image

from .inference import Classifier, available_models
from .preprocess import load_rgb

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 40_000_000


@lru_cache(maxsize=None)
def get_classifier(key: str) -> Classifier:
    return Classifier(key)


def read_report(name: str):
    path = REPORT_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


@app.get("/")
def index():
    return render_template(
        "index.html",
        models=available_models(),
        metrics=read_report("metrics.json"),
        data=read_report("data_summary.json"),
    )


@app.get("/reports/<path:filename>")
def reports(filename):
    return send_from_directory(REPORT_DIR, filename)


@app.get("/health")
def health():
    return jsonify(status="ok", models=list(available_models()))


@app.post("/api/predict")
def predict():
    models = available_models()
    if not models:
        return jsonify(error="Model belum tersedia. Jalankan training terlebih dahulu."), 503
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify(error="Pilih sebuah gambar terlebih dahulu."), 400
    try:
        img = load_rgb(upload.stream)
    except (OSError, ValueError, Image.DecompressionBombError):
        return jsonify(error="Berkas tidak dapat dibaca sebagai gambar (gunakan JPG/PNG/WebP)."), 400
    img.thumbnail((720, 720))

    choice = request.form.get("model", "both")
    keys = list(models) if choice == "both" else [choice]
    if any(k not in models for k in keys):
        return jsonify(error="Model tidak dikenal."), 400

    preview = io.BytesIO()
    img.save(preview, format="JPEG", quality=90)
    return jsonify(
        image="data:image/jpeg;base64," + base64.b64encode(preview.getvalue()).decode(),
        results=[{"model": models[k], **get_classifier(k).predict(img)} for k in keys],
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Ukuran gambar maksimal 8 MB."), 413


if __name__ == "__main__":
    app.run(debug=False, port=5000)
