"""
============================================================
LUNGBEAT-DLBEA
CNN + BiLSTM BASELINE
============================================================

Author : Supriya Rao

Architecture:
    Log-Mel Spectrogram
            ↓
           CNN
            ↓
        BiLSTM
            ↓
      Fully Connected
            ↓
     3-Class Prediction

Classes:
    Healthy
    Asthma
    COPD
============================================================
"""

import torch
import torch.nn as nn


# ============================================================
# CNN + BiLSTM MODEL
# ============================================================

class CNNBiLSTM(nn.Module):

    def __init__(
        self,
        num_classes=3,
        hidden_size=128,
        num_layers=2,
        dropout=0.3
    ):

        super().__init__()


        # ====================================================
        # CNN FEATURE EXTRACTOR
        # ====================================================

        self.cnn = nn.Sequential(

            # ------------------------------------------------
            # Block 1
            # ------------------------------------------------

            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2
            ),


            # ------------------------------------------------
            # Block 2
            # ------------------------------------------------

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2
            ),


            # ------------------------------------------------
            # Block 3
            # ------------------------------------------------

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2
            )

        )


        # ====================================================
        # BIDIRECTIONAL LSTM
        # ====================================================

        # Input after CNN:
        #
        # 128 channels
        # frequency dimension = 16
        # time dimension      = 16
        #
        # We treat the time dimension as the sequence.
        #
        # Each timestep therefore has:
        #
        # 128 × 16 = 2048 features

        self.lstm = nn.LSTM(

            input_size=128 * 16,

            hidden_size=hidden_size,

            num_layers=num_layers,

            batch_first=True,

            bidirectional=True,

            dropout=dropout if num_layers > 1 else 0.0
        )


        # ====================================================
        # CLASSIFIER
        # ====================================================

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            hidden_size * 2,
            num_classes
        )


    # ========================================================
    # FORWARD
    # ========================================================

    def forward(self, x):

        # ----------------------------------------------------
        # CNN
        # ----------------------------------------------------

        x = self.cnn(x)

        # Shape:
        #
        # Batch × Channels × Frequency × Time

        batch_size = x.size(0)

        channels = x.size(1)

        frequency = x.size(2)

        time_steps = x.size(3)


        # ----------------------------------------------------
        # Rearrange for LSTM
        # ----------------------------------------------------

        x = x.permute(
            0,
            3,
            1,
            2
        )

        # Batch × Time × Channels × Frequency

        x = x.contiguous().view(
            batch_size,
            time_steps,
            channels * frequency
        )

        # ----------------------------------------------------
        # BiLSTM
        # ----------------------------------------------------

        x, _ = self.lstm(x)

        # ----------------------------------------------------
        # Use final temporal representation
        # ----------------------------------------------------

        x = x[:, -1, :]

        # ----------------------------------------------------
        # Dropout
        # ----------------------------------------------------

        x = self.dropout(x)

        # ----------------------------------------------------
        # Classification
        # ----------------------------------------------------

        x = self.classifier(x)

        return x