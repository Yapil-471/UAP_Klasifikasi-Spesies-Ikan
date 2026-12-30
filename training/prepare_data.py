"""Siapkan data: kumpulkan foto ASLI, split per foto, baru augmentasi (rasio maks. 1:4).

Urutan ini penting. Kalau augmentasi dilakukan sebelum split, variasi dari foto yang sama
masuk ke data latih dan data uji sekaligus (data leakage) dan akurasi tampak semu tinggi.
"""
import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

EXTS = {".jpg", ".jpeg", ".png"}
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


def find_originals(roots):
    """Kelas = nama folder pertama di bawah root. Folder ground truth (GT) dan duplikat dilewati."""
    found, seen = defaultdict(list), set()
    for root in map(Path, roots):
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in EXTS:
                continue
            parts = path.relative_to(root).parts
            if len(parts) < 2 or any(p.upper() == "GT" or p.upper().endswith(" GT") for p in parts[:-1]):
                continue
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            if digest not in seen:
                seen.add(digest)
                found[parts[0]].append(path)
    return dict(sorted(found.items()))


def augment(img, rng):
    """Satu variasi acak: flip, rotasi, zoom, kecerahan, dan kontras."""
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    w, h = img.size
    fill = img.getpixel((0, 0))
    img = img.rotate(rng.uniform(-30, 30), resample=Image.BILINEAR, fillcolor=fill)
    scale = rng.uniform(0.82, 1.0)
    cw, ch = int(w * scale), int(h * scale)
    left, top = rng.randint(0, w - cw), rng.randint(0, h - ch)
    img = img.crop((left, top, left + cw, top + ch))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.25))
    return ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.2))


def prepare(raw_dirs, out_dir, ratio=4, seed=42):
    if not 0 <= ratio <= 4:
        raise SystemExit("Modul membatasi augmentasi maksimal 1:4.")
    classes = find_originals(raw_dirs)
    if len(classes) < 3:
        raise SystemExit(f"Hanya {len(classes)} kelas ditemukan di {raw_dirs}. Periksa path dataset.")
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        if not (out / "split.csv").exists():
            raise SystemExit(f"{out} sudah berisi berkas lain. Pilih folder kosong.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    rows, per_class = [], {}
    for label, files in classes.items():
        files = files.copy()
        rng.shuffle(files)
        n = len(files)
        if n < 7:
            raise SystemExit(f"Kelas {label} hanya punya {n} foto, terlalu sedikit untuk di-split.")
        n_val = round(n * SPLITS["val"])
        n_test = round(n * SPLITS["test"])
        assigned = ["val"] * n_val + ["test"] * n_test + ["train"] * (n - n_val - n_test)
        per_class[label] = n
        for i, (src, split) in enumerate(zip(files, assigned)):
            folder = out / split / label
            folder.mkdir(parents=True, exist_ok=True)
            with Image.open(src) as opened:
                img = ImageOps.exif_transpose(opened).convert("RGB")
            img.thumbnail((640, 640))
            for a in range(ratio + 1):
                name = f"{i:05d}_{a}.jpg"
                (img if a == 0 else augment(img, rng)).save(folder / name, quality=95)
                rows.append((split, label, f"{split}/{label}/{name}", str(src), int(a > 0)))

    with open(out / "split.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "label", "file", "source", "augmented"])
        writer.writerows(rows)

    originals = sum(per_class.values())
    summary = {
        "classes": list(classes),
        "original_per_class": per_class,
        "total_original": originals,
        "total_augmented": originals * ratio,
        "total_images": originals * (ratio + 1),
        "ratio": ratio,
        "seed": seed,
        "split_counts": {s: sum(r[0] == s for r in rows) for s in SPLITS},
    }
    (out / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if summary["total_images"] < 3000:
        need = -(-(3000 - summary["total_images"]) // (ratio + 1))
        print(f"\nPERINGATAN: total {summary['total_images']} gambar, di bawah minimum modul (3000). "
              f"Tambahkan minimal {need} foto asli lewat --raw folder_tambahan.")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", nargs="+", required=True, help="folder berisi subfolder per kelas (mis. NA_Fish_Dataset)")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--ratio", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    prepare(a.raw, a.out, a.ratio, a.seed)
