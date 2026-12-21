"""Custom CNN modelini sifirdan egitir. Calistirma: python src/train_cnn.py"""

import torch
import torch.nn as nn
import torch.optim as optim

from cnn_model import PlantCNN
from plant_dataset import create_dataloaders
from train_utils import DEVICE, fit, set_seed


# Egitim ayarlari
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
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

    model = PlantCNN(num_classes=len(classes)).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Validation loss 1 epoch'tan uzun sure iyilesmezse lr yariya iner
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )

    print("\nCNN egitimi basliyor...\n", flush=True)

    fit(
        model=model, name="cnn", title="Custom CNN",
        train_loader=train_loader, val_loader=val_loader, classes=classes,
        criterion=criterion, optimizer=optimizer, scheduler=scheduler,
        epochs=EPOCHS
    )


if __name__ == "__main__":
    main()
