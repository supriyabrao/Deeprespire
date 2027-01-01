"""
============================================================
DLBEA Dataset

Author : Supriya Rao
============================================================
"""

from pathlib import Path
import random

import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset


class DLBEADataset(Dataset):

    def __init__(
        self,
        csv_file,
        feature_root="datasets/logmel",
        train=True
    ):

        self.df = pd.read_csv(csv_file)

        self.feature_root = Path(feature_root)

        self.train = train

        self.label_map = {
            "Healthy": 0,
            "Asthma": 1,
            "COPD": 2
        }

    # ==========================================================
    # SpecAugment
    # ==========================================================

    def spec_augment(self, feature):

        feature = feature.copy()

        # ------------------------------
        # Frequency Masking
        # ------------------------------

        num_freq_masks = random.randint(1, 2)

        for _ in range(num_freq_masks):

            width = random.randint(4, 10)

            start = random.randint(
                0,
                feature.shape[0] - width
            )

            feature[start:start + width, :] = feature.mean()

        # ------------------------------
        # Time Masking
        # ------------------------------

        num_time_masks = random.randint(1, 2)

        for _ in range(num_time_masks):

            width = random.randint(4, 12)

            start = random.randint(
                0,
                feature.shape[1] - width
            )

            feature[:, start:start + width] = feature.mean()

        return feature

    # ==========================================================
    # Dataset Length
    # ==========================================================

    def __len__(self):

        return len(self.df)

    # ==========================================================
    # Get Item
    # ==========================================================

    def __getitem__(self, index):

        row = self.df.iloc[index]

        feature = np.load(
            self.feature_root /
            row.feature_path
        )

        # Apply augmentation only during training
        if self.train:
            feature = self.spec_augment(feature)

        feature = torch.tensor(
            feature,
            dtype=torch.float32
        )

        feature = feature.unsqueeze(0)

        label = torch.tensor(
            self.label_map[row.label],
            dtype=torch.long
        )

        return feature, label