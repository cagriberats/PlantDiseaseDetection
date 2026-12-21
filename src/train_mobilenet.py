"""
MobileNetV2'yi iki asamali transfer learning ile egitir.
Calistirma: python src/train_mobilenet.py

Asama 1 (ilk 2 epoch): ImageNet katmanlari dondurulur, yalnizca yeni son
katman egitilir. Rastgele baslayan son katmanin buyuk hatalari, hazir
agirliklari bozmaz.

Asama 2 (kalan 8 epoch): Tum model dusuk learning rate ile egitilir
(fine-tuning) ve yaprak goruntulerine uyum saglar.
"""

import torch
import torch.nn as nn
import torch.optim as optim

from mobilenet_model import create_mobilenet, set_backbone_trainable
from plant_dataset import create_dataloaders
from train_utils import DEVICE, fit, set_seed


# Egitim ayarlari (batch, epoch ve seed CNN ile ayni)
BATCH_SIZE = 32
EPOCHS = 10
FROZEN_EPOCHS = 2
HEAD_LEARNING_RATE = 0.001
FINETUNE_LEARNING_RATE = 0.0001
SEED = 42


def main():

    set_seed(SEED)

    print("Kullanilan cihaz:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Test kumesi egitimde kullanilmaz
    train_loader, val_loader, _, classes = create_dataloaders(batch_size=BATCH_SIZE)

    print("Sinif sayisi:", len(classes))
    print("Train goruntu sayisi:", len(train_loader.dataset))
    print("Validation goruntu sayisi:", len(val_loader.dataset))

    model = create_mobilenet(num_classes=len(classes)).to(DEVICE)
    set_backbone_trainable(model, False)

    criterion = nn.CrossEntropyLoss()

    # Dondurulmus parametrelerin gradyani olmadigi icin Adam onlari atlar
    optimizer = optim.Adam(model.parameters(), lr=HEAD_LEARNING_RATE)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )

    def start_finetuning(epoch):
        """Asama 2'nin ilk epoch'unda tum katmanlari acar, lr'yi dusurur."""
        if epoch == FROZEN_EPOCHS + 1:
            set_backbone_trainable(model, True)
            for group in optimizer.param_groups:
                group["lr"] = FINETUNE_LEARNING_RATE
            print("Asama 2: tum katmanlar egitime acildi.", flush=True)

    print("\nMobileNetV2 egitimi basliyor...\n", flush=True)

    fit(
        model=model, name="mobilenet", title="MobileNetV2",
        train_loader=train_loader, val_loader=val_loader, classes=classes,
        criterion=criterion, optimizer=optimizer, scheduler=scheduler,
        epochs=EPOCHS, on_epoch_start=start_finetuning
    )


if __name__ == "__main__":
    main()
