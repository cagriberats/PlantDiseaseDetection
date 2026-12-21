
import json
import csv
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "PlantVillage-Dataset" / "raw" / "color"
MAP_FILE = ROOT / "PlantVillage-Dataset" / "leaf-map.json"
OUTPUT_FILE = ROOT / "results" / "leafmap_coverage.csv"

EXTENSIONS = {".jpg", ".jpeg", ".png"}

with open(MAP_FILE, "r", encoding="utf-8") as f:
    leaf_map = json.load(f)

results = defaultdict(lambda: {
    "total": 0,
    "matched": 0,
    "unmatched": 0
})

total_images = 0
total_matched = 0
total_unmatched = 0

for class_dir in sorted(IMAGE_DIR.iterdir()):

    if not class_dir.is_dir():
        continue

    class_name = class_dir.name

    for image_path in class_dir.iterdir():

        if image_path.suffix.lower() not in EXTENSIONS:
            continue

        total_images += 1
        results[class_name]["total"] += 1

        # GitHub loader ile ayni dosya adi normalizasyonu
        identifier = image_path.name.replace("_final_masked", "")

        if "___" in identifier:
            identifier = identifier.split("___")[-1]

        identifier = identifier.split("copy")[0]
        identifier = Path(identifier).stem.lower().strip()

        suggestions = leaf_map.get(identifier)

        matched_leaf = None

        if suggestions:
            if len(suggestions) == 1:
                matched_leaf = suggestions[0]
            else:
                for suggestion in suggestions:
                    if class_name in suggestion:
                        matched_leaf = suggestion
                        break

        if matched_leaf:
            results[class_name]["matched"] += 1
            total_matched += 1
        else:
            results[class_name]["unmatched"] += 1
            total_unmatched += 1

print("\nLEAF MAP ESLESME RAPORU")
print("=" * 65)

for class_name, data in sorted(results.items()):

    percentage = (
        data["matched"] / data["total"] * 100
        if data["total"] else 0
    )

    print(
        f"{class_name}: "
        f"{data['matched']}/{data['total']} "
        f"(%{percentage:.2f})"
    )

print("\nGENEL SONUC")
print("=" * 65)
print("Toplam goruntu:", total_images)
print("Eslesen:", total_matched)
print("Eslesmeyen:", total_unmatched)

coverage = total_matched / total_images * 100

print(f"Eslesme orani: %{coverage:.2f}")

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.writer(f)
    writer.writerow([
        "class_name",
        "total",
        "matched",
        "unmatched"
    ])

    for class_name, data in sorted(results.items()):
        writer.writerow([
            class_name,
            data["total"],
            data["matched"],
            data["unmatched"]
        ])

print("\nRapor kaydedildi:", OUTPUT_FILE)
