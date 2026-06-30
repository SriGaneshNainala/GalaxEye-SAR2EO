"""Loss functions for Pix2Pix training, including an optional VGG
perceptual loss term used in the ablation (with vs. without perceptual loss).
"""

import torch
import torch.nn as nn
import torchvision.models as tv_models


class VGGPerceptualLoss(nn.Module):
    """Perceptual loss using features from a pretrained VGG16 (ImageNet
    weights -- permitted per assignment Section 8: pretrained backbones
    are allowed, must be cited). Operates on images in [-1, 1]; internally
    rescales to ImageNet normalisation."""

    def __init__(self, layers=(3, 8, 15, 22)):
        super().__init__()
        vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1).features
        vgg.eval()
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg
        self.layers = set(layers)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.criterion = nn.L1Loss()

    def _prep(self, x):
        x = (x + 1.0) / 2.0  # [-1,1] -> [0,1]
        return (x - self.mean) / self.std

    def forward(self, pred, target):
        pred_n = self._prep(pred)
        target_n = self._prep(target)
        loss = 0.0
        x, y = pred_n, target_n
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            y = layer(y)
            if i in self.layers:
                loss = loss + self.criterion(x, y)
            if i >= max(self.layers):
                break
        return loss


def gan_loss(pred, target_is_real, criterion=None):
    criterion = criterion or nn.BCEWithLogitsLoss()
    target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
    return criterion(pred, target)
