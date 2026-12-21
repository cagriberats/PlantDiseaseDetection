"""MobileNetV2 ile transfer learning modeli."""

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


def create_mobilenet(num_classes=38, pretrained=True):
    """
    ImageNet agirlikli MobileNetV2'yi yukler ve 1000 sinifli son katmani
    bizim sinif sayimiza gore yeni bir katmanla degistirir.
    """
    weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v2(weights=weights)

    in_features = model.classifier[1].in_features  # 1280
    model.classifier[1] = nn.Linear(in_features, num_classes)

    return model


def set_backbone_trainable(model, trainable):
    """Ozellik cikaran (ImageNet'ten gelen) katmanlari dondurur veya acar."""
    for param in model.features.parameters():
        param.requires_grad = trainable


if __name__ == "__main__":

    model = create_mobilenet()
    output = model(torch.randn(2, 3, 224, 224))
    print("Cikti boyutu:", output.shape)
    print("Toplam parametre:", sum(p.numel() for p in model.parameters()))

    set_backbone_trainable(model, False)
    print("Asama 1'de egitilen parametre:",
          sum(p.numel() for p in model.parameters() if p.requires_grad))
