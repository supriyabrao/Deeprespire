"""
============================================================
DLBEA

CNN + BiLSTM + Attention Network

Author : Supriya Rao
============================================================
"""

import torch
import torch.nn as nn


class DLBEA(nn.Module):

    def __init__(self, num_classes=3):

        super().__init__()

        # --------------------------------------------------
        # CNN Feature Extractor
        # --------------------------------------------------

        self.cnn = nn.Sequential(

            nn.Conv2d(
                1,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(),

            nn.MaxPool2d(2)

        )

        # --------------------------------------------------
        # BiLSTM
        # --------------------------------------------------

        self.lstm = nn.LSTM(

            input_size=128 * 16,

            hidden_size=128,

            num_layers=2,

            batch_first=True,

            bidirectional=True

        )

        # --------------------------------------------------
        # Attention
        # --------------------------------------------------

        self.attention = nn.Linear(
            256,
            1
        )

        # --------------------------------------------------
        # Classifier
        # --------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Linear(
                256,
                128
            ),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(
                128,
                num_classes
            )

        )

    def forward(self, x):

        # ---------------- CNN ----------------

        x = self.cnn(x)

        # (B,128,16,16)

        batch = x.size(0)

        x = x.permute(
            0,
            3,
            1,
            2
        )

        x = x.reshape(
            batch,
            16,
            128 * 16
        )

        # ---------------- LSTM ----------------

        x, _ = self.lstm(x)

        # ---------------- Attention ----------------

        weights = torch.softmax(
            self.attention(x),
            dim=1
        )

        x = torch.sum(
            weights * x,
            dim=1
        )

        # ---------------- Classifier ----------------

        return self.classifier(x)