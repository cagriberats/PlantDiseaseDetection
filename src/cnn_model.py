
import torch
import torch.nn as nn


class PlantCNN(nn.Module):

    def __init__(self, num_classes=38):
        super(PlantCNN, self).__init__()

        self.features = nn.Sequential(

            # 1. Convolution Block
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # 2. Convolution Block
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # 3. Convolution Block
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # 4. Convolution Block
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":

    model = PlantCNN(num_classes=38)

    sample_input = torch.randn(32, 3, 224, 224)

    output = model(sample_input)

    print("Model testi basarili!")
    print("Girdi boyutu:", sample_input.shape)
    print("Cikti boyutu:", output.shape)

    total_params = sum(p.numel() for p in model.parameters())

    print("Toplam parametre sayisi:", total_params)
