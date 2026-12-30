"""Preprocessing yang dipakai BERSAMA oleh training dan web, agar hasilnya konsisten."""
import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # statistik ImageNet
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_rgb(source) -> Image.Image:
    """Buka gambar, ikuti rotasi EXIF (foto ponsel), lalu ubah ke RGB."""
    return ImageOps.exif_transpose(Image.open(source)).convert("RGB")


def to_array(img: Image.Image) -> np.ndarray:
    """PIL RGB -> float32 berbentuk (3, 224, 224) yang sudah dinormalisasi."""
    resized = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = np.asarray(resized, dtype=np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)
