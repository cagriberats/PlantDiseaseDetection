
import torch

from plant_dataset import create_dataloaders


def main():

    print("DataLoader testi basliyor...\n")

    train_loader, val_loader, test_loader, classes = create_dataloaders(
        batch_size=32
    )

    print("Veri setleri yuklendi.")
    print(f"Sinif sayisi: {len(classes)}")
    print(f"Train batch sayisi: {len(train_loader)}")
    print(f"Validation batch sayisi: {len(val_loader)}")
    print(f"Test batch sayisi: {len(test_loader)}")

    # İlk batch'i al
    images, labels = next(iter(train_loader))

    print("\nIlk batch bilgileri:")
    print("Goruntu boyutu:", images.shape)
    print("Etiket boyutu:", labels.shape)
    print("Etiket ornekleri:", labels[:10].tolist())

    print("\nGPU kontrolu:")
    print("CUDA kullanilabilir:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nDataLoader testi basarili!")


if __name__ == "__main__":
    main()
