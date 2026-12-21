"""
Egitilmis iki modeli RESMI TEST kumesinde degerlendirir ve karsilastirir.
Calistirma: python src/evaluate.py

results/ altina yazilanlar:
  model_comparison.csv / .png   genel metrikler
  per_class_f1.csv / .png       sinif bazinda F1
  confusion_matrix_<model>.png  karisiklik matrisleri
  top_confusions.csv            en cok karistirilan sinif ciftleri
  test_predictions.csv          her goruntunun tahmini
"""

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
)

from cnn_model import PlantCNN
from create_validation_split import LEAF_MAP_FILE, get_group
from mobilenet_model import create_mobilenet
from plant_dataset import SPLIT_DIR, create_dataloaders
from train_utils import DEVICE, MODEL_DIR, RESULT_DIR, USE_AMP

# anahtar: (gorunen ad, modeli kuran fonksiyon, grafik rengi)
MODELS = {
    "cnn": ("Custom CNN", lambda n: PlantCNN(num_classes=n), "#f47230"),
    "mobilenet": ("MobileNetV2", lambda n: create_mobilenet(n, pretrained=False), "#257de0"),
}

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def load_model(key, classes):
    """En iyi validation sonucundaki agirliklari yukler."""
    checkpoint = torch.load(
        MODEL_DIR / f"best_{key}_model.pth", map_location=DEVICE, weights_only=True
    )
    # Sinif sirasi farkli olsaydi etiketler yanlis yorumlanirdi
    assert checkpoint["classes"] == classes

    model = MODELS[key][1](len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(DEVICE).eval()


@torch.inference_mode()
def predict(model, loader):
    """Kume icin gercek etiketleri ve tahminleri dondurur."""
    labels, predictions = [], []

    for images, batch_labels in loader:
        with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
            outputs = model(images.to(DEVICE, non_blocking=True))
        predictions.append(outputs.argmax(dim=1).cpu())
        labels.append(batch_labels)

    return torch.cat(labels).numpy(), torch.cat(predictions).numpy()


@torch.inference_mode()
def measure_speed(model, repeats=100):
    """Tek goruntu icin ortalama tahmin suresi (ms); goruntu okuma haric."""
    image = torch.randn(1, 3, 224, 224, device=DEVICE)

    def sync():
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

    for _ in range(20):  # isinma
        model(image)
    sync()
    start = time.perf_counter()
    for _ in range(repeats):
        model(image)
    sync()
    return 1000 * (time.perf_counter() - start) / repeats


def find_related_test_images(test_data):
    """
    Ayni yaprak/fotograf grubundan bir goruntusu train veya validation'da
    bulunan test goruntulerini isaretler.
    """
    with open(LEAF_MAP_FILE, "r", encoding="utf-8") as f:
        leaf_map = json.load(f)

    seen = {
        get_group(path, leaf_map)[0]
        for name in ("train", "validation")
        for path in pd.read_csv(SPLIT_DIR / f"{name}.csv")["image_path"]
    }
    return np.array([get_group(p, leaf_map)[0] in seen for p in test_data["image_path"]])


def compute_metrics(labels, predictions):
    """
    Macro ortalama: her sinif esit agirlikli. Sinif boyutlari cok farkli
    oldugu icin accuracy'nin gizleyebilecegi zayif siniflari gosterir.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    return {
        "accuracy": 100 * accuracy_score(labels, predictions),
        "precision_macro": 100 * precision,
        "recall_macro": 100 * recall,
        "f1_macro": 100 * f1,
    }


def short(name):
    return name.replace("___", " - ").replace("_", " ").strip()


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def plot_comparison(table):
    """Dort genel metrigi iki model icin yan yana nokta olarak gosterir."""
    metrics = [
        ("accuracy", "Accuracy"), ("precision_macro", "Precision (macro)"),
        ("recall_macro", "Recall (macro)"), ("f1_macro", "F1-Score (macro)"),
    ]
    fig, ax = plt.subplots(figsize=(9, 4))
    y = np.arange(len(metrics))[::-1]
    values = {k: [table.loc[k, m] for m, _ in metrics] for k in MODELS}

    ax.hlines(y, values["cnn"], values["mobilenet"], color="#c2c2c2", lw=2, zorder=1)
    for key, (title, _, color) in MODELS.items():
        ax.scatter(values[key], y, s=90, color=color, edgecolor="white",
                   linewidth=2, label=title, zorder=2)
        for value, row in zip(values[key], y):
            ax.annotate(f"%{value:.2f}", (value, row), xytext=(0, 9),
                        textcoords="offset points", ha="center", color=INK, fontsize=9)

    ax.set_yticks(y, [label for _, label in metrics])
    ax.set_ylim(-0.5, len(metrics) - 0.4)
    ax.margins(x=0.12)
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("Test basarisi (%) - eksen 0'dan baslamaz", color=MUTED)
    ax.set_title("Test kumesinde model karsilastirmasi", loc="left", color=INK, pad=28)
    ax.legend(frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    style(ax)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "model_comparison.png", dpi=200)
    plt.close(fig)


def plot_per_class(per_class):
    """Sinif bazinda F1; CNN'in en zayif oldugu sinif en ustte."""
    data = per_class.sort_values("cnn", ascending=False)
    y = np.arange(len(data))

    fig, ax = plt.subplots(figsize=(10, 11))
    ax.hlines(y, data["cnn"], data["mobilenet"], color="#c2c2c2", lw=2, zorder=1)
    for key, (title, _, color) in MODELS.items():
        ax.scatter(data[key], y, s=60, color=color, edgecolor="white",
                   linewidth=1.5, label=title, zorder=2)

    ax.set_yticks(y, [short(c) for c in data["class_name"]], fontsize=8)
    ax.set_ylim(-0.7, len(data) - 0.3)
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("F1-Score (%) - eksen 0'dan baslamaz", color=MUTED)
    ax.set_title("Sinif bazinda test F1-Score", loc="left", color=INK, pad=28)
    ax.legend(frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    style(ax)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "per_class_f1.png", dpi=200)
    plt.close(fig)


def plot_confusion(matrix, classes, key):
    """Renk: gercek sinifin yuzdesi. Hucredeki sayi: goruntu adedi."""
    percent = 100 * matrix / matrix.sum(axis=1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list(
        "blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]
    )
    names = [short(c) for c in classes]

    fig, ax = plt.subplots(figsize=(16, 15))
    image = ax.imshow(percent, cmap=cmap, vmin=0, vmax=100)

    for i, j in zip(*np.nonzero(matrix)):
        ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=6.5,
                color="white" if percent[i, j] > 45 else INK)

    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("Tahmin edilen sinif")
    ax.set_ylabel("Gercek sinif")
    ax.set_title(f"{MODELS[key][0]} - Confusion Matrix (test kumesi, goruntu adedi)")
    ax.spines[:].set_color("#c2c2c2")
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="Gercek sinifin yuzdesi (%)")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f"confusion_matrix_{key}.png", dpi=160)
    plt.close(fig)


def main():

    _, _, test_loader, classes = create_dataloaders(batch_size=64)
    test_data = test_loader.dataset.data[["image_path", "class_name"]].copy()

    related = find_related_test_images(test_data)
    print(f"Test goruntusu: {len(test_data)} | train/validation ile iliskili: {related.sum()}")

    plants = np.array([c.split("___")[0] for c in classes])
    rows, confusions = {}, []
    per_class = pd.DataFrame({"class_name": classes})

    for key, (title, _, _) in MODELS.items():

        model = load_model(key, classes)
        labels, predictions = predict(model, test_loader)

        test_data[f"prediction_{key}"] = [classes[i] for i in predictions]
        per_class[key] = 100 * f1_score(
            labels, predictions, labels=range(len(classes)), average=None, zero_division=0
        )

        clean = compute_metrics(labels[~related], predictions[~related])
        wrong = labels != predictions
        rows[key] = {
            "model": title,
            **compute_metrics(labels, predictions),
            "accuracy_iliskisiz": clean["accuracy"],
            "f1_macro_iliskisiz": clean["f1_macro"],
            "hatali_tahmin": int(wrong.sum()),
            "bitki_turu_yanlis": int((plants[labels] != plants[predictions]).sum()),
            "parametre": sum(p.numel() for p in model.parameters()),
            "dosya_mb": (MODEL_DIR / f"best_{key}_model.pth").stat().st_size / 1024**2,
            "tahmin_ms": measure_speed(model),
        }

        matrix = confusion_matrix(labels, predictions, labels=range(len(classes)))
        plot_confusion(matrix, classes, key)

        errors = matrix.copy()
        np.fill_diagonal(errors, 0)
        for index in np.argsort(errors, axis=None)[::-1][:10]:
            i, j = np.unravel_index(index, errors.shape)
            if errors[i, j]:
                confusions.append({
                    "model": title, "gercek": classes[i], "tahmin": classes[j],
                    "adet": errors[i, j], "gercek_sinif_yuzdesi": 100 * errors[i, j] / matrix[i].sum(),
                })

    table = pd.DataFrame(rows).T
    per_class["test_goruntu"] = np.bincount(labels, minlength=len(classes))

    table.to_csv(RESULT_DIR / "model_comparison.csv", index=False)
    per_class.to_csv(RESULT_DIR / "per_class_f1.csv", index=False)
    pd.DataFrame(confusions).to_csv(RESULT_DIR / "top_confusions.csv", index=False)
    test_data.assign(iliskili=related).to_csv(RESULT_DIR / "test_predictions.csv", index=False)

    plot_comparison(table)
    plot_per_class(per_class)

    print("\n" + table.T.to_string())
    print("\nSonuclar kaydedildi:", RESULT_DIR)


if __name__ == "__main__":
    main()
