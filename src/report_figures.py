"""
Rapor sekillerini kayitli sonuclardan uretir (egitim veya test yapmaz).
Calistirma: python src/report_figures.py  ->  rapor/sekiller/

Sekiller IEEE sablonunun tek sutun genisligine (3.5 inc) gore hazirlanir.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from PIL import Image

from plant_dataset import DATASET_DIR, ROOT_DIR
from train_utils import RESULT_DIR

OUT_DIR = ROOT_DIR / "rapor" / "sekiller"
WIDTH = 3.45

CNN_COLOR, MOBILENET_COLOR = "#f47230", "#257de0"
INK, MUTED, GRID = "#191919", "#555555", "#e7e7e7"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
})

TURKISH = {
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Mısır - Gri yaprak lekesi",
    "Corn_(maize)___Common_rust_": "Mısır - Pas",
    "Corn_(maize)___Northern_Leaf_Blight": "Mısır - Kuzey yaprak yanıklığı",
    "Corn_(maize)___healthy": "Mısır - Sağlıklı",
    "Potato___healthy": "Patates - Sağlıklı",
    "Potato___Late_blight": "Patates - Geç yanıklık",
    "Tomato___Bacterial_spot": "Domates - Bakteriyel leke",
    "Tomato___Early_blight": "Domates - Erken yanıklık",
    "Tomato___Late_blight": "Domates - Geç yanıklık",
    "Tomato___Leaf_Mold": "Domates - Yaprak küfü",
    "Tomato___Septoria_leaf_spot": "Domates - Septoria lekesi",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Domates - Kırmızı örümcek",
    "Tomato___Target_Spot": "Domates - Hedef leke",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Domates - Sarı yaprak kıvırcıklığı",
    "Tomato___Tomato_mosaic_virus": "Domates - Mozaik virüsü",
    "Tomato___healthy": "Domates - Sağlıklı",
    "Apple___Apple_scab": "Elma - Karaleke",
    "Raspberry___healthy": "Ahududu - Sağlıklı",
    "Grape___healthy": "Üzüm - Sağlıklı",
    "Grape___Black_rot": "Üzüm - Siyah çürüklük",
}


def save(fig, name):
    fig.savefig(OUT_DIR / name, dpi=300)
    plt.close(fig)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b5b5b5")
    ax.tick_params(length=0, colors=MUTED)
    ax.set_axisbelow(True)


def plot_samples():
    """Test kumesinden sinif basina bir ornek (sabit seed ile secilir)."""
    names = [
        "Tomato___healthy", "Tomato___Early_blight", "Tomato___Target_Spot",
        "Apple___Apple_scab", "Grape___Black_rot", "Potato___Late_blight",
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "Corn_(maize)___Northern_Leaf_Blight",
    ]
    data = pd.read_csv(RESULT_DIR / "test_predictions.csv")

    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 2.25))
    for ax, name in zip(axes.flat, names):
        path = data[data.class_name == name].sample(1, random_state=1).image_path.iloc[0]
        ax.imshow(Image.open(DATASET_DIR / path).convert("RGB"))
        ax.set_title(TURKISH[name].replace(" - ", "\n").replace("Kuzey yaprak ", "Kuzey yap. "),
                     fontsize=7, pad=2, color=INK)
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.89, bottom=0.01, wspace=0.06, hspace=0.32)
    save(fig, "ornekler.png")


def plot_curves():
    """Iki modelin kayip ve dogruluk egrileri; kesikli cizgi egitim kumesi."""
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.7), sharex=True)

    for key, title, color in [
        ("cnn", "Özgün ESA", CNN_COLOR), ("mobilenet", "MobileNetV2", MOBILENET_COLOR)
    ]:
        h = pd.read_csv(RESULT_DIR / f"{key}_history.csv")
        for ax, metric in zip(axes, ("loss", "acc")):
            ax.plot(h.epoch, h[f"train_{metric}"], color=color, lw=1.2, ls="--",
                    label=f"{title}, eğitim")
            ax.plot(h.epoch, h[f"val_{metric}"], color=color, lw=1.6, marker="o", ms=3,
                    label=f"{title}, doğrulama")

    axes[0].set_ylabel("Kayıp")
    axes[1].set_ylabel("Doğruluk (%)")
    axes[1].set_xlabel("Devir")
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.6)
        clean(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=2, frameon=False,
               columnspacing=1.2, handlelength=2.2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save(fig, "egitim_egrileri.png")


def plot_weakest_classes(count=10):
    """Ozgun modelin en dusuk F1 aldigi siniflar."""
    data = pd.read_csv(RESULT_DIR / "per_class_f1.csv").nsmallest(count, "cnn")[::-1]
    y = np.arange(count)

    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    ax.hlines(y, data.cnn, data.mobilenet, color="#c2c2c2", lw=1.3, zorder=1)
    for key, title, color, marker in [
        ("cnn", "Özgün ESA", CNN_COLOR, "o"), ("mobilenet", "MobileNetV2", MOBILENET_COLOR, "D")
    ]:
        ax.scatter(data[key], y, s=24, color=color, marker=marker, label=title, zorder=2)
    ax.set_yticks(y, [TURKISH[c] for c in data.class_name])
    ax.set_xlabel("F1 skoru (%)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    clean(ax)
    ax.spines["left"].set_visible(False)
    fig.legend(loc="upper center", ncols=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "zayif_siniflar.png")


def plot_confusion_detail():
    """Ozgun modelin misir ve domates siniflarindaki karisiklik matrisi."""
    data = pd.read_csv(RESULT_DIR / "test_predictions.csv")
    classes = sorted(c for c in data.class_name.unique() if c.startswith(("Corn", "Tomato")))
    counts = pd.crosstab(data.class_name, data.prediction_cnn).reindex(
        index=classes, columns=sorted(data.class_name.unique()), fill_value=0
    )
    percent = 100 * counts.div(counts.sum(axis=1), axis=0)
    matrix, percent = counts[classes].to_numpy(), percent[classes].to_numpy()

    cmap = LinearSegmentedColormap.from_list(
        "blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    ax.imshow(percent, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i, j in zip(*np.nonzero(matrix)):
        ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=5.5 if matrix[i, j] < 1000 else 4.4,
                color="white" if percent[i, j] > 45 else INK)

    numbers = range(1, len(classes) + 1)
    ax.set_yticks(range(len(classes)), [f"{TURKISH[c]} ({n})" for n, c in zip(numbers, classes)],
                  fontsize=6.5)
    ax.set_xticks(range(len(classes)), numbers, fontsize=6.5)
    ax.tick_params(length=0)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    ax.spines[:].set_color("#b5b5b5")
    fig.tight_layout(pad=0.3)
    save(fig, "karisiklik_misir_domates.png")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_samples()
    plot_curves()
    plot_weakest_classes()
    plot_confusion_detail()
    print("Sekiller kaydedildi:", OUT_DIR)
