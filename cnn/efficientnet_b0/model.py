"""
============================================================
LUNGBEAT-DLBEA
EFFICIENTNET-B0 BASELINE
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

from torchvision.models import efficientnet_b0


class EfficientNetB0Model(nn.Module):

    def __init__(
        self,
        num_classes=3
    ):

        super().__init__()

        # ----------------------------------------------------
        # EfficientNet-B0
        #
        # weights=None:
        # Training from scratch for a fair comparison with
        # the other models.
        # ----------------------------------------------------

        self.model = efficientnet_b0(
            weights=None
        )

        # ----------------------------------------------------
        # Modify first convolution
        #
        # Original:
        #     3-channel RGB
        #
        # Our input:
        #     1-channel Log-Mel
        # ----------------------------------------------------

        original_conv = (
            self.model.features[0][0]
        )

        self.model.features[0][0] = nn.Conv2d(
            in_channels=1,
            out_channels=original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False
        )

        # ----------------------------------------------------
        # Replace classifier
        # ----------------------------------------------------

        in_features = (
            self.model.classifier[1].in_features
        )

        self.model.classifier[1] = nn.Linear(
            in_features,
            num_classes
        )


    def forward(
        self,
        x
    ):

        return self.model(x)