"""
============================================================
LUNGBEAT-DLBEA
RESNET18 BASELINE
============================================================

Input:
    128 x 128 Log-Mel spectrogram

Classes:
    Healthy
    Asthma
    COPD
============================================================
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18


class ResNet18Model(nn.Module):

    def __init__(
        self,
        num_classes=3
    ):

        super().__init__()

        # ----------------------------------------------------
        # Load ResNet18 architecture
        # ----------------------------------------------------

        self.model = resnet18(
            weights=None
        )

        # ----------------------------------------------------
        # Modify first convolution
        #
        # Original ResNet:
        #   3-channel RGB input
        #
        # Our input:
        #   1-channel Log-Mel
        # ----------------------------------------------------

        self.model.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        # ----------------------------------------------------
        # Replace final classifier
        # ----------------------------------------------------

        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            num_classes
        )


    def forward(
        self,
        x
    ):

        return self.model(x)