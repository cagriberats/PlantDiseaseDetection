
from pathlib import Path
from collections import Counter
import csv
from PIL import Image

# Proje ana dizini
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# PlantVillage renkli görüntü klasörü
DATASET_PATH = PROJECT_ROOT / "PlantVillage-Dataset" / "raw" / "color"

# Sonuç klasörü
RESULTS_PATH = PROJECT_ROOT / "results"
RESULTS_PATH.mkdir(exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def analyze_dataset():

    print("=" * 55)
    print("PLANTVILLAGE DATASET ANALYSIS")
    print("=" * 55)

    if not DATASET_PATH.exists():
        print("HATA: Veri seti klasoru bulunamadi!")
        print("Aranan yol:", DATASET_PATH)
        return

    class_counts = {}
    dimension_counts = Counter()
    total_images = 0
    valid_images = 0
    corrupted_images = 0

    class_folders = sorted(
        [folder for folder in DATASET_PATH.iterdir() if folder.is_dir()]
    )

    print(f"\nBulunan sinif sayisi: {len(class_folders)}")

    csv_rows = []

    for class_folder in class_folders:

        images = [
            file for file in class_folder.rglob("*")
            if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        image_count = len(images)
        class_counts[class_folder.name] = image_count
        total_images += image_count

        # Her siniftan ornek goruntuleri kontrol et
        for image_path in images[:3]:
            try:
                with Image.open(image_path) as img:
                    dimension_counts[img.size] += 1
                    valid_images += 1
            except Exception:
                corrupted_images += 1

        csv_rows.append({
            "class_name": class_folder.name,
            "image_count": image_count
        })

        print(f"{class_folder.name}: {image_count} goruntu")

    print("\n" + "=" * 55)
    print("GENEL SONUCLAR")
    print("=" * 55)

    print("Toplam sinif:", len(class_counts))
    print("Toplam goruntu:", total_images)
    print("Kontrol edilen ornek goruntu:", valid_images)
    print("Bozuk ornek goruntu:", corrupted_images)

    if class_counts:
        print("\nEn fazla goruntu bulunan 5 sinif:")

        for name, count in sorted(
            class_counts.items(),
            key=lambda item: item[1],
            reverse=True
        )[:5]:
            print(f"{name}: {count}")

        print("\nEn az goruntu bulunan 5 sinif:")

        for name, count in sorted(
            class_counts.items(),
            key=lambda item: item[1]
        )[:5]:
            print(f"{name}: {count}")

    print("\nOrnek goruntu boyutlari:")
    for dimensions, count in dimension_counts.items():
        print(f"{dimensions}: {count} ornek")

    # CSV olarak kaydet
    csv_path = RESULTS_PATH / "class_distribution.csv"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["class_name", "image_count"]
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\nSinif dagilimi kaydedildi:", csv_path)
    print("\nAnaliz tamamlandi!")


if __name__ == "__main__":
    analyze_dataset()
