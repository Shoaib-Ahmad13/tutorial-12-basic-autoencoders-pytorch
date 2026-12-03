"""Autoencoder architectures compared in Tutorial 12.

HandoutConvAE      — exactly the handout's code (74,497 parameters):
                     Conv(32)→MaxPool→Conv(64)→MaxPool | Conv(64)→UpSample→Conv(32)→UpSample→Conv(1, sigmoid)
                     Its "latent space" is the 7x7x64 feature map = 3,136 numbers — 4x MORE than the 784 input pixels,
                     so it does not really compress the image.
DenseAE            — fully connected autoencoder, 784 → hidden… → code → …hidden → 784.
                     ``DenseAE(())`` is the simplest possible autoencoder (one dense layer each way).
ConvBottleneckAE   — what the handout's TEXT describes: convolutional encoder → **dense latent layer** → decoder of
                     **transposed convolutions**. Stride-2 convolutions downsample 28→14→7.
DeepConvAE         — improved model: two 3x3 convolutions per resolution, batch normalisation, dense latent layer,
                     transposed-convolution decoder mirroring the encoder.
"""

from __future__ import annotations

import torch
from torch import nn


class HandoutConvAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Upsample(scale_factor=2),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(), nn.Upsample(scale_factor=2),
            nn.Conv2d(32, 1, 3, padding=1), nn.Sigmoid(),
        )
        self.code_size = 7 * 7 * 64

    def encode(self, x):
        return self.encoder(x).flatten(1)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def _mlp(sizes, last=None):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    if last is not None:
        layers.append(last)
    return nn.Sequential(*layers)


class DenseAE(nn.Module):
    def __init__(self, hidden: tuple[int, ...] = (512, 256, 128), code_size: int = 32) -> None:
        super().__init__()
        self.code_size = code_size
        self.encoder = nn.Sequential(nn.Flatten(), _mlp([784, *hidden, code_size]))
        self.decoder = _mlp([code_size, *reversed(hidden), 784], nn.Sigmoid())

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.decoder(self.encoder(x)).view(-1, 1, 28, 28)


class ConvBottleneckAE(nn.Module):
    def __init__(self, code_size: int = 32) -> None:
        super().__init__()
        self.code_size = code_size
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.ReLU(),  # 28 → 14
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),  # 14 → 7
            nn.Flatten(), nn.Linear(64 * 7 * 7, code_size),  # dense latent representation
        )
        self.decoder = nn.Sequential(
            nn.Linear(code_size, 64 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),  # 7 → 14
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid(),  # 14 → 28
        )

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def _conv_bn(c_in, c_out, stride=1):
    return [nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1), nn.BatchNorm2d(c_out), nn.ReLU()]


def _deconv_bn(c_in, c_out):
    return [nn.ConvTranspose2d(c_in, c_out, 3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(c_out), nn.ReLU()]


class DeepConvAE(nn.Module):
    def __init__(self, code_size: int = 32) -> None:
        super().__init__()
        self.code_size = code_size
        self.encoder = nn.Sequential(
            *_conv_bn(1, 32), *_conv_bn(32, 32, stride=2),  # 28 → 14
            *_conv_bn(32, 64), *_conv_bn(64, 64, stride=2),  # 14 → 7
            nn.Flatten(), nn.Linear(64 * 7 * 7, code_size),
        )
        self.decoder = nn.Sequential(
            nn.Linear(code_size, 64 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (64, 7, 7)),
            *_deconv_bn(64, 64), *_conv_bn(64, 32),  # 7 → 14
            *_deconv_bn(32, 32), nn.Conv2d(32, 1, 3, padding=1), nn.Sigmoid(),  # 14 → 28
        )

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class MNISTClassifier(nn.Module):
    """Small CNN trained on clean digits; used to check whether reconstructions are still recognisable."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)
