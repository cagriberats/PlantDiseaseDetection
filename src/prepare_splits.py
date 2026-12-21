
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = ROOT / "PlantVillage-Dataset"

TRAIN_FILE = ROOT / "dataset" / "splits" / "color_train.txt"
TEST_FILE = ROOT / "dataset" / "splits" / "color_test.txt"


def read_split(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


train_paths = read_split(TRAIN_FILE)
test_paths = read_split(TEST_FILE)

print("=" * 55)
print("PLANTVILLAGE SPLIT VALIDATION")
print("=" * 55)

# Dosya yollarını kontrol et
train_missing = [
    p for p in train_paths
    if not (DATASET_ROOT / p).is_file()
]

test_missing = [
    p for p in test_paths
    if not (DATASET_ROOT / p).is_file()
]

# Eğitim ve test arasında ortak görüntü var mı?
overlap = set(train_paths) & set(test_paths)

# Sınıf dağılımları
train_classes = Counter(
    Path(p).parent.name for p in train_paths
)

test_classes = Counter(
    Path(p).parent.name for p in test_paths
)

print("\nTRAIN")
print("Toplam:", len(train_paths))
print("Eksik dosya:", len(train_missing))
print("Tekil dosya:", len(set(train_paths)))
print("Sinif sayisi:", len(train_classes))

print("\nTEST")
print("Toplam:", len(test_paths))
print("Eksik dosya:", len(test_missing))
print("Tekil dosya:", len(set(test_paths)))
print("Sinif sayisi:", len(test_classes))

print("\nORTAK DOSYA SAYISI:", len(overlap))

print("\nSINIF DAGILIMI")
for class_name in sorted(set(train_classes) | set(test_classes)):
    print(
        f"{class_name}: "
        f"Train={train_classes[class_name]}, "
        f"Test={test_classes[class_name]}"
    )

if train_missing:
    print("\nEksik train dosyalarindan ilk 5:")
    print(*train_missing[:5], sep="\n")

if test_missing:
    print("\nEksik test dosyalarindan ilk 5:")
    print(*test_missing[:5], sep="\n")

print("\nKontrol tamamlandi.")
