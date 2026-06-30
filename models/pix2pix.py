"""
Pix2Pix model: U-Net generator (1-channel SAR -> 3-channel EO) and a
PatchGAN discriminator, following Isola et al. 2017, adapted for
single-channel SAR input.
"""

import torch
import torch.nn as nn


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class UNetDown(nn.Module):
    def __init__(self, in_ch, out_ch, normalize=True, dropout=0.0):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1, bias=not normalize)]
        if normalize:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class UNetUp(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x, skip):
        x = self.model(x)
        return torch.cat([x, skip], dim=1)


class UNetGenerator(nn.Module):
    """8-level U-Net generator, 256x256 -> 256x256, in_channels=1 (SAR),
    out_channels=3 (RGB EO). Capacity (base filter count) is configurable
    for the generator-capacity ablation."""

    def __init__(self, in_channels=1, out_channels=3, base_filters=64):
        super().__init__()
        f = base_filters
        self.down1 = UNetDown(in_channels, f, normalize=False)
        self.down2 = UNetDown(f, f * 2)
        self.down3 = UNetDown(f * 2, f * 4)
        self.down4 = UNetDown(f * 4, f * 8, dropout=0.5)
        self.down5 = UNetDown(f * 8, f * 8, dropout=0.5)
        self.down6 = UNetDown(f * 8, f * 8, dropout=0.5)
        self.down7 = UNetDown(f * 8, f * 8, dropout=0.5)
        self.down8 = UNetDown(f * 8, f * 8, normalize=False, dropout=0.5)

        self.up1 = UNetUp(f * 8, f * 8, dropout=0.5)
        self.up2 = UNetUp(f * 16, f * 8, dropout=0.5)
        self.up3 = UNetUp(f * 16, f * 8, dropout=0.5)
        self.up4 = UNetUp(f * 16, f * 8, dropout=0.5)
        self.up5 = UNetUp(f * 16, f * 4)
        self.up6 = UNetUp(f * 8, f * 2)
        self.up7 = UNetUp(f * 4, f)

        self.final = nn.Sequential(
            nn.ConvTranspose2d(f * 2, out_channels, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        d8 = self.down8(d7)

        u1 = self.up1(d8, d7)
        u2 = self.up2(u1, d6)
        u3 = self.up3(u2, d5)
        u4 = self.up4(u3, d4)
        u5 = self.up5(u4, d3)
        u6 = self.up6(u5, d2)
        u7 = self.up7(u6, d1)
        return self.final(u7)


class PatchGANDiscriminator(nn.Module):
    """70x70 PatchGAN. Input is the concatenation of SAR (1ch) and EO (3ch)
    -> 4 channels, conditional discriminator."""

    def __init__(self, in_channels=4, base_filters=64):
        super().__init__()
        f = base_filters

        def block(in_ch, out_ch, normalize=True, stride=2):
            layers = [nn.Conv2d(in_ch, out_ch, 4, stride=stride, padding=1, bias=not normalize)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(in_channels, f, normalize=False),
            *block(f, f * 2),
            *block(f * 2, f * 4),
            *block(f * 4, f * 8, stride=1),
            nn.Conv2d(f * 8, 1, 4, stride=1, padding=1),
        )

    def forward(self, sar, eo):
        x = torch.cat([sar, eo], dim=1)
        return self.model(x)
