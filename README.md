# Yapay Sinir Ağları ile Bitki Yapraklarında Hastalık Tespiti

Yaprak fotoğrafından bitki türünü ve hastalığı (38 sınıf) tahmin eden bir derin öğrenme projesi.
Sıfırdan eğitilen özgün bir evrişimli sinir ağı (Custom CNN) ile ImageNet ağırlıklarıyla başlatılan
MobileNetV2 (transfer learning) aynı veri ve aynı eğitim koduyla karşılaştırılmıştır.

**Hazırlayanlar:** Çağrı Berat Şimşek, Berat Akbay

**Referans makale:** S. P. Mohanty, D. P. Hughes, M. Salathé, "Using Deep Learning for Image-Based
Plant Disease Detection," *Frontiers in Plant Science*, 7:1419, 2016.
[doi:10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419)

## Sonuçlar (resmi test kümesi, 10 709 görüntü)

| Ölçüt | Custom CNN | MobileNetV2 | Mohanty vd. (GoogLeNet, transfer) |
|---|---|---|---|
| Accuracy | %96.98 | %99.55 | %99.35 |
| Precision (macro) | %96.33 | %99.43 | – |
| Recall (macro) | %95.39 | %99.33 | – |
| F1-Score (macro) | %95.58 | %99.38 | 0.9934 (ortalama F1) |
| Parametre sayısı | 427 174 | 2 272 550 | – |

Her model 10 devir (epoch), tek bir rastgele başlangıç değeriyle (seed 42) eğitilmiştir.
Ayrıntılar ve sınırlılıklar raporda: [`Proje_Raporu_Taslak.docx`](Proje_Raporu_Taslak.docx)

![Model karşılaştırması](results/model_comparison.png)

## Klasör yapısı

```
src/              Kodlar (aşağıdaki sırayla çalıştırılır)
dataset/splits/   Train / validation / test listeleri
models/           Eğitilmiş modeller (best_cnn_model.pth, best_mobilenet_model.pth)
results/          Eğitim geçmişi, grafikler, test metrikleri, confusion matrix'ler
Proje_Raporu_Taslak.docx   IEEE formatında proje raporu
```

## Kurulum

Python 3.11 ile denenmiştir. Deneyler NVIDIA RTX 4050 (6 GB) üzerinde yapılmıştır.

```powershell
python -m venv venv
venv\Scripts\activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Veri seti bu depoda yoktur (birkaç GB). Proje klasörünün içine indirilmelidir:

```powershell
git clone https://github.com/spMohanty/PlantVillage-Dataset
```

Görüntüler `PlantVillage-Dataset/raw/color` altında, yaprak eşleşme dosyası
`PlantVillage-Dataset/leaf-map.json` konumunda olmalıdır.

## Çalıştırma sırası

| Adım | Komut | Ne yapar |
|---|---|---|
| 1 | `python src/create_validation_split.py` | Resmi eğitim listesini yaprak gruplarına göre train / validation olarak böler |
| 2 | `python src/train_cnn.py` | Custom CNN'i sıfırdan eğitir (yaklaşık 11 dk) |
| 3 | `python src/train_mobilenet.py` | MobileNetV2'yi iki aşamalı transfer learning ile eğitir (yaklaşık 14 dk) |
| 4 | `python src/evaluate.py` | İki modeli test kümesinde değerlendirir, metrikleri ve grafikleri `results/` altına yazar |
| 5 | `python src/report_figures.py` | Rapor şekillerini `rapor/sekiller/` altına üretir (klasör depoda yoktur, şekiller raporun içindedir) |

Eğitilmiş modeller depoda olduğu için 2. ve 3. adımlar atlanıp doğrudan 4. adım çalıştırılabilir.

Yardımcı betikler: `analyze_dataset.py`, `visualize_dataset.py`, `show_samples.py` (veri analizi),
`prepare_splits.py`, `check_leaf_coverage.py` (resmi ayrımın ve yaprak eşleşmesinin kontrolü),
`test_dataloader.py` (veri yükleme testi).

## Yöntemle ilgili not

Veri setinde aynı yaprağın birden çok fotoğrafı vardır. İlk rastgele validation ayrımında, yaprak
kimliği bilinen validation görüntülerinin tamamının yaprağı train kümesinde de bulunuyordu.
Bu nedenle validation kümesi yaprak gruplarına göre (`StratifiedGroupKFold`) yeniden oluşturulmuştur.
Görüntülerin yaklaşık %24'ünün yaprak kimliği bilinmediği için bunlarda yalnızca aynı fotoğrafın
kopyaları gruplanabilmiştir.
