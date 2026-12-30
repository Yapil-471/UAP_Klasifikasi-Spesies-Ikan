"""Latih ResNet50 dan MobileNetV2 (transfer learning), evaluasi, lalu ekspor ke ONNX.

    python -m training.train --data data/processed
"""
import argparse
import copy
import json
import random
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from app.inference import Classifier
from app.preprocess import load_rgb, to_array

NAMES = {"resnet50": "ResNet50", "mobilenet_v2": "MobileNetV2"}


class FishDataset(Dataset):
    def __init__(self, root: Path, classes: list):
        self.items = [(p, i) for i, c in enumerate(classes) for p in sorted((root / c).glob("*.jpg"))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        return torch.from_numpy(to_array(load_rgb(path))), label


def build_model(name: str, n_classes: int, pretrained: bool):
    """Kembalikan (model, lapisan klasifikasi baru)."""
    if name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
        return model, model.fc
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
    model.classifier[1] = nn.Linear(model.last_channel, n_classes)
    return model, model.classifier[1]


class WithFeatures(nn.Module):
    """Model yang juga mengeluarkan fitur konvolusi terakhir (dipakai Grad-CAM)."""

    def __init__(self, name, model):
        super().__init__()
        self.name, self.m = name, model

    def forward(self, x):
        m = self.m
        if self.name == "resnet50":
            x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
            features = m.layer4(m.layer3(m.layer2(m.layer1(x))))
            return m.fc(torch.flatten(m.avgpool(features), 1)), features
        features = m.features(x)
        pooled = torch.flatten(nn.functional.adaptive_avg_pool2d(features, 1), 1)
        return m.classifier(pooled), features


def run_epoch(model, loader, criterion, device, optimizer=None, head=None):
    training = optimizer is not None
    model.train(training)
    if training and head is not None:  # tahap 1: BatchNorm backbone ikut dibekukan
        model.eval()
        head.train()
    total, preds, labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(y)
            preds += logits.argmax(1).tolist()
            labels += y.tolist()
    f1 = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)[2]
    return total / len(labels), accuracy_score(labels, preds), float(f1), labels, preds


def fit(name, loaders, class_weights, args, device):
    model, head = build_model(name, len(class_weights), not args.no_pretrained)
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    history, best_score, best_state = [], (-1.0, float("inf")), None

    # Tahap 1: latih kepala saja. Tahap 2: fine-tuning seluruh jaringan dengan LR kecil.
    for stage, epochs, lr in (("head", args.head_epochs, 1e-3), ("finetune", args.ft_epochs, 1e-4)):
        for p in model.parameters():
            p.requires_grad = stage == "finetune"
        for p in head.parameters():
            p.requires_grad = True
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(epochs, 1))
        stale = 0
        for epoch in range(epochs):
            tr_loss, tr_acc, *_ = run_epoch(model, loaders["train"], criterion, device, optimizer,
                                            head if stage == "head" else None)
            va_loss, va_acc, va_f1, *_ = run_epoch(model, loaders["val"], criterion, device)
            scheduler.step()
            history.append(dict(stage=stage, train_loss=tr_loss, val_loss=va_loss, train_acc=tr_acc, val_acc=va_acc))
            print(f"[{name}] {stage} {epoch + 1}/{epochs} train={tr_acc:.3f} val={va_acc:.3f} f1={va_f1:.3f}")
            # model terbaik dipilih dari F1 validasi; jika seri, loss validasi terkecil
            if va_f1 > best_score[0] or (va_f1 == best_score[0] and va_loss < best_score[1]):
                best_score, best_state, stale = (va_f1, va_loss), copy.deepcopy(model.state_dict()), 0
            else:
                stale += 1
                if stale >= args.patience:
                    break
    model.load_state_dict(best_state)
    return model, criterion, history


def plot_history(history, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, label in ((axes[0], "loss", "Loss"), (axes[1], "acc", "Akurasi")):
        ax.plot([h[f"train_{key}"] for h in history], label="train")
        ax.plot([h[f"val_{key}"] for h in history], label="validasi")
        ax.set_title(f"{label} - {title}")
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(cm, classes, title, path):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Sebenarnya")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def export(name, model, classes, model_dir: Path):
    model = model.cpu().eval()
    head = model.fc if name == "resnet50" else model.classifier[1]
    np.save(model_dir / f"{name}_weights.npy", head.weight.detach().numpy())
    torch.onnx.export(
        WithFeatures(name, model).eval(), torch.zeros(1, 3, 224, 224), str(model_dir / f"{name}.onnx"),
        input_names=["image"], output_names=["logits", "features"], opset_version=17, dynamo=False,
    )
    (model_dir / "classes.json").write_text(json.dumps(classes, indent=2))


def results_table(metrics):
    lines = ["| Model | Akurasi | Presisi | Recall | F1 macro | Akurasi foto asli | Ukuran (MB) | Inferensi CPU (ms) |",
             "|---|---|---|---|---|---|---|---|"]
    for m in metrics.values():
        lines.append(f"| {m['name']} | {m['accuracy']:.2%} | {m['precision']:.2%} | {m['recall']:.2%} | {m['f1']:.2%} "
                     f"| {m['accuracy_original']:.2%} | {m['size_mb']} | {m['latency_ms']} |")
    return "\n".join(lines)


def update_readme(table, readme=Path("README.md")):
    start, end = "<!-- HASIL:MULAI -->", "<!-- HASIL:SELESAI -->"
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        if start in text and end in text:
            graphs = "\n\n".join(f"![{n}](reports/cm_{k}.png)\n![{n}](reports/history_{k}.png)" for k, n in NAMES.items())
            body = f"{start}\n{table}\n\n{graphs}\n{end}"
            readme.write_text(text.split(start)[0] + body + text.split(end)[1], encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/processed")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--head-epochs", type=int, default=5)
    p.add_argument("--ft-epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true", help="hanya untuk uji coba tanpa internet")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    data, model_dir, report_dir = Path(args.data), Path(args.models_dir), Path(args.reports_dir)
    model_dir.mkdir(exist_ok=True)
    report_dir.mkdir(exist_ok=True)
    classes = json.loads((data / "data_summary.json").read_text())["classes"]
    datasets = {s: FishDataset(data / s, classes) for s in ("train", "val", "test")}
    loaders = {s: DataLoader(d, args.batch_size, shuffle=s == "train", num_workers=args.workers)
               for s, d in datasets.items()}

    # bobot kelas untuk mengimbangi kelas yang fotonya lebih sedikit
    counts = np.bincount([label for _, label in datasets["train"].items], minlength=len(classes))
    class_weights = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32)
    is_original = np.array([path.stem.endswith("_0") for path, _ in datasets["test"].items])

    metrics = {}
    for name, display in NAMES.items():
        started = time.time()
        model, criterion, history = fit(name, loaders, class_weights, args, device)
        train_minutes = (time.time() - started) / 60
        *_, labels, preds = run_epoch(model, loaders["test"], criterion, device)
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
        report = classification_report(labels, preds, labels=range(len(classes)), target_names=classes, zero_division=0)
        (report_dir / f"classification_{name}.txt").write_text(report)
        plot_confusion(confusion_matrix(labels, preds, labels=range(len(classes))), classes,
                       f"Confusion matrix - {display}", report_dir / f"cm_{name}.png")
        plot_history(history, display, report_dir / f"history_{name}.png")
        export(name, model, classes, model_dir)

        clf = Classifier(name, model_dir)
        sample = to_array(load_rgb(datasets["test"].items[0][0]))[None]
        timings = []
        for _ in range(21):
            t = time.perf_counter()
            clf.session.run(None, {"image": sample})
            timings.append((time.perf_counter() - t) * 1000)

        metrics[name] = dict(
            name=display, accuracy=accuracy_score(labels, preds), precision=float(precision),
            recall=float(recall), f1=float(f1),
            accuracy_original=accuracy_score(np.array(labels)[is_original], np.array(preds)[is_original]),
            params_million=round(sum(q.numel() for q in model.parameters()) / 1e6, 2),
            size_mb=round((model_dir / f"{name}.onnx").stat().st_size / 1e6, 1),
            latency_ms=round(float(np.median(timings[1:])), 1),
            train_minutes=round(train_minutes, 1), epochs_run=len(history),
        )

    (report_dir / "metrics.json").write_text(json.dumps(
        {"models": metrics, "test_images": len(is_original), "test_originals": int(is_original.sum())}, indent=2))
    shutil.copy(data / "data_summary.json", report_dir / "data_summary.json")
    shutil.copy(data / "split.csv", report_dir / "split.csv")
    table = results_table(metrics)
    update_readme(table)
    print(table)


if __name__ == "__main__":
    main()
