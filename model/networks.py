
# VYREON V0.1
# GAN Architecture
# AEQIRO Technologies

import torch
import torch.nn as nn

from config import (
    LATENT_DIM,
    IMAGE_CHANNELS,
    FEATURES
)


class Generator(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            # 1x1 -> 4x4
            nn.ConvTranspose2d(
                LATENT_DIM, FEATURES * 4,
                4, 1, 0, bias=False
            ),
            nn.BatchNorm2d(FEATURES * 4),
            nn.ReLU(True),

            # 4x4 -> 8x8
            nn.ConvTranspose2d(
                FEATURES * 4, FEATURES * 2,
                4, 2, 1, bias=False
            ),
            nn.BatchNorm2d(FEATURES * 2),
            nn.ReLU(True),

            # 8x8 -> 16x16
            nn.ConvTranspose2d(
                FEATURES * 2, FEATURES,
                4, 2, 1, bias=False
            ),
            nn.BatchNorm2d(FEATURES),
            nn.ReLU(True),

            # 16x16 -> 32x32
            nn.ConvTranspose2d(
                FEATURES, IMAGE_CHANNELS,
                4, 2, 1, bias=False
            ),
            nn.Tanh()
        )

    def forward(self, noise):
        return self.network(noise)


class Discriminator(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            # 32x32 -> 16x16
            nn.Conv2d(
                IMAGE_CHANNELS, FEATURES,
                4, 2, 1, bias=False
            ),
            nn.LeakyReLU(0.2, inplace=True),

            # 16x16 -> 8x8
            nn.Conv2d(
                FEATURES, FEATURES * 2,
                4, 2, 1, bias=False
            ),
            nn.BatchNorm2d(FEATURES * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # 8x8 -> 4x4
            nn.Conv2d(
                FEATURES * 2, FEATURES * 4,
                4, 2, 1, bias=False
            ),
            nn.BatchNorm2d(FEATURES * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # 4x4 -> 1x1
            nn.Conv2d(
                FEATURES * 4, 1,
                4, 1, 0, bias=False
            )
        )

    def forward(self, image):
        return self.network(image)


def initialize_weights(layer):

    if isinstance(
        layer,
        (nn.Conv2d, nn.ConvTranspose2d)
    ):
        nn.init.normal_(
            layer.weight.data, 0.0, 0.02
        )

    elif isinstance(layer, nn.BatchNorm2d):
        nn.init.normal_(
            layer.weight.data, 1.0, 0.02
        )
        nn.init.constant_(
            layer.bias.data, 0
        )

        if isinstance(
            layer,
            (nn.Conv2d, nn.ConvTranspose2d)
        ):
            nn.init.normal_(
                layer.weight.data, 0.0, 0.02
            )

        elif isinstance(layer, nn.BatchNorm2d):
            nn.init.normal_(
                layer.weight.data, 1.0, 0.02
            )
            nn.init.constant_(
                layer.bias.data, 0
            )

