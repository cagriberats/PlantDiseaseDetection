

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

    class_name = get_class(path)
    #dosya adinı sadeleştirme 
    identifier = Path(path).name.replace("_final_masked", "")
    identifier = identifier.split("___")[-1]
    identifier = re.sub(r"\.(jpe?g|png)$", "", identifier, flags=re.IGNORECASE)
    identifier = identifier.split("copy")[0].lower().strip()

    suggestions = leaf_map.get(identifier, [])
    #dosyaları gruplara ayırıma
    if len(suggestions) == 1:
        return suggestions[0], True

    for suggestion in suggestions:
        if class_name in suggestion:
            return suggestion, True


    return f"bilinmiyor|{class_name}|{identifier}", False


def main():
    # bu kod daha önce hazırlanmış olan leaf_map.json dosyasını pythona sözlük olarak yükler.
    with open(LEAF_MAP_FILE, "r", encoding="utf-8") as f:
        leaf_map = json.load(f)

    all_train = read_paths(TRAIN_FILE)
    test_paths = read_paths(TEST_FILE)

    labels = [get_class(p) for p in all_train]
    groups = [get_group(p, leaf_map)[0] for p in all_train]

    # yüzde 10 u validation olarak kullan sınıf oranlarını koru
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(splitter.split(all_train, labels, groups))

    splits = {
        "train": [all_train[i] for i in train_idx],
        "validation": [all_train[i] for i in val_idx],
        "test": test_paths,
    }

    # kumeler arasinda ortak yaprak kalmadigini dogrular
    split_groups = {
        name: {get_group(p, leaf_map)[0] for p in paths}
        for name, paths in splits.items()
    }

    print("ORTAK YAPRAK GRUBU KONTROLU")
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        print(f"{a} - {b}: {len(split_groups[a] & split_groups[b])}")

    assert not split_groups["train"] & split_groups["validation"]

    # her sinif validationda temsil edilir
    assert {get_class(p) for p in splits["validation"]} == set(labels)
    #kümeleri ayrı csv dosyalarına yaz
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

    # sinif dagiliminı yazdırma 
    counts = {name: Counter(map(get_class, paths)) for name, paths in splits.items()}

    print("\nSINIF DAGILIMI (train / validation / test)")
    for class_name in sorted(set(labels)):
        print(
            f"{class_name}: "
            + " / ".join(str(counts[name][class_name]) for name in splits)
        )


if __name__ == "__main__":
    main()
