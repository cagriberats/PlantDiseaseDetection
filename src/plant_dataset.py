
from pathlib import Path

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# Proje ana dizini
ROOT_DIR = Path(__file__).resolve().parent.parent

# Veri setinin bulunduğu klasör
DATASET_DIR = ROOT_DIR / "PlantVillage-Dataset"

# Train, validation ve test CSV dosyaları
SPLIT_DIR = ROOT_DIR / "dataset" / "splits"


# ImageNet normalizasyon değerleri
# MobileNetV2 önceden eğitilmiş ağırlıklarıyla uyumludur.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# Eğitim verileri için dönüşümler
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1,
        saturation=0.1
    ),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


# Validation ve test için dönüşümler
# Bu verilerde rastgele değişiklik yapmıyoruz.
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


class PlantDataset(Dataset):

    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform

        # Sınıf isimlerini sayısal etiketlere dönüştür
        self.classes = sorted(self.data["class_name"].unique())

        self.class_to_idx = {
            class_name: index
            for index, class_name in enumerate(self.classes)
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = DATASET_DIR / row["image_path"]

        # Görüntüyü RGB formatında aç
        image = Image.open(image_path).convert("RGB")

        # Sınıf ismini sayısal etikete dönüştür
        label = self.class_to_idx[row["class_name"]]

        # Görüntü dönüşümlerini uygula
        if self.transform:
            image = self.transform(image)

        return image, label


def create_dataloaders(batch_size=32, num_workers=6):
    """
    num_workers: goruntuleri arka planda hazirlayan islem sayisi.
    0 olursa GPU, goruntulerin okunmasini beklerken bosta kalir.
    """

    loader_settings = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        # Islemleri her epoch'ta yeniden baslatma (Windows'ta yavas)
        "persistent_workers": num_workers > 0,
    }

    train_csv = SPLIT_DIR / "train.csv"
    validation_csv = SPLIT_DIR / "validation.csv"
    test_csv = SPLIT_DIR / "test.csv"

    train_dataset = PlantDataset(
        train_csv,
        transform=train_transform
    )

    validation_dataset = PlantDataset(
        validation_csv,
        transform=eval_transform
    )

    test_dataset = PlantDataset(
        test_csv,
        transform=eval_transform
    )

    # Sınıf eşleşmelerinin bütün kümelerde aynı olması gerekiyor.
    assert train_dataset.classes == validation_dataset.classes
    assert train_dataset.classes == test_dataset.classes

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_settings
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **loader_settings
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_settings
    )

    return (
        train_loader,
        validation_loader,
        test_loader,
        train_dataset.classes
    )
