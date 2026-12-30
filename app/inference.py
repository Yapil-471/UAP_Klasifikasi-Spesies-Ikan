"""Inferensi ONNX + Grad-CAM. Tidak membutuhkan PyTorch, sehingga server tetap ringan."""
import base64
import io
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .preprocess import to_array

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_NAMES = {"resnet50": "ResNet50", "mobilenet_v2": "MobileNetV2"}


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


def compute_cam(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Grad-CAM pada blok konvolusi terakhir.

    Kedua model berakhir dengan: fitur A (K,H,W) -> global average pooling -> satu lapisan linear.
    Untuk skor kelas c, gradien dY_c/dA_k = w_ck / (H*W), sehingga bobot Grad-CAM
    alpha_k sebanding dengan w_ck. Maka heatmap = ReLU(sum_k w_ck * A_k).
    """
    cam = np.maximum(np.tensordot(weights, features, axes=1), 0)
    peak = cam.max()
    return cam / peak if peak > 0 else cam


def heatmap_png(cam: np.ndarray, size: tuple) -> str:
    """Ubah CAM kecil (7x7) menjadi PNG berwarna sebesar gambar, dalam bentuk data URI."""
    big = Image.fromarray((cam * 255).astype(np.uint8)).resize(size, Image.BICUBIC)
    v = np.asarray(big, dtype=np.float32) / 255.0
    rgb = np.stack([np.clip(1.5 - np.abs(4 * v - c), 0, 1) for c in (3, 2, 1)], axis=-1)
    buf = io.BytesIO()
    Image.fromarray((rgb * 255).astype(np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class Classifier:
    def __init__(self, key: str, model_dir: Path = MODEL_DIR):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.enable_cpu_mem_arena = False  # hemat RAM di hosting gratis
        self.session = ort.InferenceSession(
            str(model_dir / f"{key}.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.weights = np.load(model_dir / f"{key}_weights.npy")
        self.classes = json.loads((model_dir / "classes.json").read_text())

    def predict(self, img: Image.Image, top_k: int = 3) -> dict:
        x = to_array(img)[None]
        start = time.perf_counter()
        logits, features = self.session.run(["logits", "features"], {"image": x})
        elapsed = (time.perf_counter() - start) * 1000
        probs = softmax(logits[0])
        top = [
            {
                "label": self.classes[i],
                "prob": float(probs[i]),
                "heatmap": heatmap_png(compute_cam(features[0], self.weights[i]), img.size),
            }
            for i in np.argsort(probs)[::-1][:top_k]
        ]
        return {"time_ms": round(elapsed, 1), "top": top}


def available_models(model_dir: Path = MODEL_DIR) -> dict:
    if not (model_dir / "classes.json").exists():
        return {}
    return {
        key: name
        for key, name in MODEL_NAMES.items()
        if (model_dir / f"{key}.onnx").exists() and (model_dir / f"{key}_weights.npy").exists()
    }
