
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

csv_path = PROJECT_ROOT / "results" / "class_distribution.csv"
output_path = PROJECT_ROOT / "results" / "class_distribution.png"

df = pd.read_csv(csv_path)

df = df.sort_values("image_count", ascending=True)

plt.figure(figsize=(12, 10))

plt.barh(df["class_name"], df["image_count"])

plt.xlabel("Image Count")
plt.ylabel("Disease Classes")
plt.title("PlantVillage Dataset - Class Distribution")

plt.tight_layout()

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()

print("Grafik kaydedildi:", output_path)
print("Toplam goruntu:", df["image_count"].sum())
print("Toplam sinif:", len(df))
