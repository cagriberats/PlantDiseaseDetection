"""
Resmi egitim listesini train (%90) ve validation (%10) olarak ayirir.

Ayni yapragin birden fazla fotografi var. Bu yuzden goruntuleri tek tek
degil, YAPRAK GRUPLARI halinde ayiriyoruz: bir yapragin butun fotograflari
ya train'de ya da validation'da bulunur. Boylece validation basarisi
"ayni yapragi daha once gormus olma" avantajiyla sismez.

Resmi test listesi hic degistirilmez.
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = ROOT / "PlantVillage-Dataset"
LEAF_MAP_FILE = DATASET_ROOT / "leaf-map.json"
SPLIT_DIR = ROOT / "dataset" / "splits"

TRAIN_FILE = SPLIT_DIR / "color_train.txt"
TEST_FILE = SPLIT_DIR / "color_test.txt"

SEED = 42


def read_paths(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def get_class(path):
    return Path(path).parent.name


def get_group(path, leaf_map):
    """
    Goruntunun ait oldugu yaprak grubunu dondurur: (grup, yaprak_biliniyor_mu)

    Dosya adi, veri setinin kendi kodundaki kuralla sadelestirilir
    ve leaf-map.json icinde aranir.
    """
    class_name = get_class(path)

    identifier = Path(path).name.replace("_final_masked", "")
    identifier = identifier.split("___")[-1]
    identifier = re.sub(r"\.(jpe?g|png)$", "", identifier, flags=re.IGNORECASE)
    # "X copy 2.jpg" dosyasi X goruntusunun kopyasidir, ayni grupta kalmali
    identifier = identifier.split("copy")[0].lower().strip()

    suggestions = leaf_map.get(identifier, [])

    if len(suggestions) == 1:
        return suggestions[0], True

    for suggestion in suggestions:
        if class_name in suggestion:
            return suggestion, True

    # Yaprak kimligi bilinmiyor: yalnizca goruntu ve varsa kopyalari gruplanir.
    return f"bilinmiyor|{class_name}|{identifier}", False


def main():

    with open(LEAF_MAP_FILE, "r", encoding="utf-8") as f:
        leaf_map = json.load(f)

    all_train = read_paths(TRAIN_FILE)
    test_paths = read_paths(TEST_FILE)

    labels = [get_class(p) for p in all_train]
    groups = [get_group(p, leaf_map)[0] for p in all_train]

    # 10 parcaya bol, ilk parcayi (%10) validation olarak kullan.
    # Stratified: sinif oranlarini korur. Group: yapraklari bolmez.
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(splitter.split(all_train, labels, groups))

    splits = {
        "train": [all_train[i] for i in train_idx],
        "validation": [all_train[i] for i in val_idx],
        "test": test_paths,
    }

    # Kumeler arasinda ortak yaprak kalmadigini dogrula
    split_groups = {
        name: {get_group(p, leaf_map)[0] for p in paths}
        for name, paths in splits.items()
    }

    print("ORTAK YAPRAK GRUBU KONTROLU")
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        print(f"{a} - {b}: {len(split_groups[a] & split_groups[b])}")

    assert not split_groups["train"] & split_groups["validation"]

    # Her sinif validation'da temsil edilmeli
    assert {get_class(p) for p in splits["validation"]} == set(labels)

    # Kaydet
    print("\nKUMELER")
    for name, paths in splits.items():

        with open(SPLIT_DIR / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "class_name"])
            writer.writerows([p, get_class(p)] for p in paths)

        unknown = sum(not get_group(p, leaf_map)[1] for p in paths)
        print(
            f"{name}: {len(paths)} goruntu, "
            f"yaprak kimligi bilinmeyen: {unknown} (%{100 * unknown / len(paths):.1f})"
        )

    # Sinif dagilimi
    counts = {name: Counter(map(get_class, paths)) for name, paths in splits.items()}

    print("\nSINIF DAGILIMI (train / validation / test)")
    for class_name in sorted(set(labels)):
        print(
            f"{class_name}: "
            + " / ".join(str(counts[name][class_name]) for name in splits)
        )


if __name__ == "__main__":
    main()
