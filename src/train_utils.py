"""
Iki modelin de (Custom CNN ve MobileNetV2) kullandigi ortak egitim kodu.

Ayni egitim dongusunu paylasmalari karsilastirmayi adil tutar:
sonuc farki egitim kodundan degil, modelden kaynaklanir.
"""

import csv
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Pencere acmadan dosyaya kaydet
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"
RESULT_DIR = ROOT_DIR / "results"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


def set_seed(seed=42):
    """Rastgeleligi sabitler; deneyler birbirine yakin sonuclarla tekrarlanir."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    """
    Veri kumesinin uzerinden bir kez gecer.
    optimizer verilirse egitim, verilmezse yalnizca degerlendirme yapar.
    Dondurur: (ortalama loss, accuracy yuzdesi)
    """
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):

        for images, labels in loader:

            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            # AMP: uygun islemleri 16 bit ile yapar (daha hizli, daha az VRAM)
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            # Son batch daha kucuk olabilir, bu yuzden goruntu sayisiyla agirlikla
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, 100 * correct / total


def save_history(history, name):
    """Epoch sonuclarini CSV olarak kaydeder."""
    with open(RESULT_DIR / f"{name}_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)


def plot_history(history, name, title):
    """Loss ve accuracy grafiklerini cizer."""
    epochs = [row["epoch"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metric, label in [
        (axes[0], "loss", "Loss"),
        (axes[1], "acc", "Accuracy (%)"),
    ]:
        ax.plot(epochs, [r[f"train_{metric}"] for r in history], marker="o", label="Train")
        ax.plot(epochs, [r[f"val_{metric}"] for r in history], marker="o", label="Validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"{title} - {label}")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(RESULT_DIR / f"{name}_training_history.png", dpi=200)
    plt.close(fig)


def fit(model, name, title, train_loader, val_loader, classes,
        criterion, optimizer, scheduler, epochs, on_epoch_start=None):
    """
    Modeli egitir. Her epoch sonunda gecmisi ve grafigi kaydeder;
    en yuksek validation accuracy'ye sahip modeli models/ altina yazar.

    on_epoch_start: istege bagli, her epoch basinda epoch numarasiyla cagrilir
    (MobileNetV2'de dondurulmus katmanlari acmak icin kullaniyoruz).
    """
    MODEL_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)

    model_path = MODEL_DIR / f"best_{name}_model.pth"
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USE_AMP)

    history = []
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):

        if on_epoch_start:
            on_epoch_start(epoch)

        start = time.time()
        lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, scaler)
        val_loss, val_acc = run_epoch(model, val_loader, criterion)

        # Validation loss iyilesmezse learning rate'i dusur
        scheduler.step(val_loss)

        seconds = time.time() - start

        history.append({
            "epoch": epoch, "lr": lr,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
            "seconds": seconds,
        })
        save_history(history, name)
        plot_history(history, name, title)

        print(
            f"Epoch [{epoch}/{epochs}] lr: {lr:.1e} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | "
            f"Sure: {seconds:.0f} sn",
            flush=True
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "epoch": epoch,
                    "val_accuracy": val_acc,
                },
                model_path
            )
            print("  En iyi model kaydedildi.", flush=True)

    print(f"\nEgitim tamamlandi. En iyi Validation Accuracy: {best_val_acc:.2f}%")
    print("Model:", model_path)

    if DEVICE.type == "cuda":
        print(f"En yuksek VRAM: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")

    return history
