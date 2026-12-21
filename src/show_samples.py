
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import random

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "PlantVillage-Dataset" / "raw" / "color"

random.seed(42)

classes = sorted([
    folder for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
])

selected_classes = random.sample(classes, 8)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))

for ax, class_folder in zip(axes.flatten(), selected_classes):

    images = [
        p for p in class_folder.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    image_path = random.choice(images)

    image = Image.open(image_path).convert("RGB")

    ax.imshow(image)
    ax.set_title(class_folder.name, fontsize=8)
    ax.axis("off")

plt.tight_layout()
plt.show()
