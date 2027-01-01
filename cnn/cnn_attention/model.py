"""
============================================================
LUNGBEAT-DLBEA
CNN + ATTENTION BASELINE
============================================================

Author : Supriya Rao

Architecture:
    Log-Mel Spectrogram
            ↓
           CNN
            ↓
     Spatial Attention
            ↓
    Global Feature Vector
            ↓
        Classifier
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
# SPATIAL ATTENTION MODULE
# ============================================================

class SpatialAttention(nn.Module):

    def __init__(self):

        super().__init__()

        self.attention = nn.Sequential(

            nn.Conv2d(
                in_channels=2,
                out_channels=1,
                kernel_size=7,
                padding=3,
                bias=False
            ),

            nn.BatchNorm2d(1),

            nn.Sigmoid()
        )


    def forward(self, x):

        # ----------------------------------------------------
        # Average pooling across channels
        # ----------------------------------------------------

        avg_attention = torch.mean(
            x,
            dim=1,
            keepdim=True
        )


        # ----------------------------------------------------
        # Maximum pooling across channels
        # ----------------------------------------------------

        max_attention, _ = torch.max(
            x,
            dim=1,
            keepdim=True
        )


        # ----------------------------------------------------
        # Combine descriptors
        # ----------------------------------------------------

        attention_input = torch.cat(
            [
                avg_attention,
                max_attention
            ],
            dim=1
        )


        # ----------------------------------------------------
        # Generate attention map
        # ----------------------------------------------------

        attention_map = self.attention(
            attention_input
        )


        # ----------------------------------------------------
        # Apply attention
        # ----------------------------------------------------

        return x * attention_map


# ============================================================
# CNN + ATTENTION MODEL
# ============================================================

class CNNAttention(nn.Module):

    def __init__(
        self,
        num_classes=3,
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
        # ATTENTION
        # ====================================================

        self.attention = SpatialAttention()


        # ====================================================
        # GLOBAL AVERAGE POOLING
        # ====================================================

        self.global_pool = nn.AdaptiveAvgPool2d(
            output_size=(1, 1)
        )


        # ====================================================
        # CLASSIFIER
        # ====================================================

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            128,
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


        # ----------------------------------------------------
        # Attention
        # ----------------------------------------------------

        x = self.attention(
            x
        )


        # ----------------------------------------------------
        # Global pooling
        # ----------------------------------------------------

        x = self.global_pool(
            x
        )


        # ----------------------------------------------------
        # Flatten
        # ----------------------------------------------------

        x = torch.flatten(
            x,
            start_dim=1
        )


        # ----------------------------------------------------
        # Dropout
        # ----------------------------------------------------

        x = self.dropout(
            x
        )


        # ----------------------------------------------------
        # Classification
        # ----------------------------------------------------

        x = self.classifier(
            x
        )

        return x
    """
============================================================
LUNGBEAT-DLBEA
CNN + ATTENTION TRAINING
============================================================

Author : Supriya Rao

Uses the same dataset split as SVM and CNN + BiLSTM.

Train       : 597
Validation  : 128
Classes     : Healthy, Asthma, COPD
============================================================
"""

import os
import time

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight

from model import CNNAttention


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

DATASET_ROOT = os.path.join(
    PROJECT_ROOT,
    "datasets"
)

TRAIN_CSV = os.path.join(
    DATASET_ROOT,
    "train.csv"
)

VALIDATION_CSV = os.path.join(
    DATASET_ROOT,
    "validation.csv"
)

FEATURE_ROOT = os.path.join(
    DATASET_ROOT,
    "logmel"
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models",
    "cnn_attention"
)

RESULT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "CNN_Attention"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 16

NUM_EPOCHS = 100

LEARNING_RATE = 0.001

PATIENCE = 10

NUM_CLASSES = 3

RANDOM_SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

torch.manual_seed(
    RANDOM_SEED
)

np.random.seed(
    RANDOM_SEED
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


print("=" * 70)
print("LUNGBEAT-DLBEA")
print("CNN + ATTENTION TRAINING")
print("=" * 70)

print()
print("Device :", device)


# ============================================================
# LABEL MAP
# ============================================================

LABEL_MAP = {
    "Healthy": 0,
    "Asthma": 1,
    "COPD": 2
}


# ============================================================
# DATASET
# ============================================================

class LogMelDataset(Dataset):

    def __init__(
        self,
        csv_file,
        feature_root
    ):

        self.df = pd.read_csv(
            csv_file
        )

        self.feature_root = feature_root


    def __len__(self):

        return len(
            self.df
        )


    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[
            index
        ]

        relative_path = str(
            row["feature_path"]
        ).replace(
            "\\",
            os.sep
        )

        feature_path = os.path.join(
            self.feature_root,
            relative_path
        )

        if not os.path.exists(
            feature_path
        ):

            raise FileNotFoundError(
                f"Feature file not found:\n"
                f"{feature_path}"
            )

        feature = np.load(
            feature_path
        )

        if feature.shape != (
            128,
            128
        ):

            raise ValueError(
                f"Unexpected feature shape "
                f"{feature.shape} at "
                f"{feature_path}"
            )

        feature = torch.tensor(
            feature,
            dtype=torch.float32
        )

        # Channel dimension
        feature = feature.unsqueeze(
            0
        )

        label = LABEL_MAP[
            row["label"]
        ]

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return (
            feature,
            label
        )


# ============================================================
# LOAD DATASETS
# ============================================================

print()
print("=" * 70)
print("LOADING DATASETS")
print("=" * 70)


train_dataset = LogMelDataset(
    TRAIN_CSV,
    FEATURE_ROOT
)

validation_dataset = LogMelDataset(
    VALIDATION_CSV,
    FEATURE_ROOT
)


print()
print(
    "Training Samples   :",
    len(train_dataset)
)

print(
    "Validation Samples :",
    len(validation_dataset)
)


# ============================================================
# VERIFY DATA DISTRIBUTION
# ============================================================

train_df = pd.read_csv(
    TRAIN_CSV
)

validation_df = pd.read_csv(
    VALIDATION_CSV
)


print()
print("Training Distribution:")

print(
    train_df["label"].value_counts()
)

print()
print("Validation Distribution:")

print(
    validation_df["label"].value_counts()
)


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

train_labels = (
    train_df["label"]
    .map(LABEL_MAP)
    .values
)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(
        train_labels
    ),
    y=train_labels
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(
    device
)


print()
print("=" * 70)
print("CLASS WEIGHTS")
print("=" * 70)

print(
    f"Healthy : {class_weights[0]:.4f}"
)

print(
    f"Asthma  : {class_weights[1]:.4f}"
)

print(
    f"COPD    : {class_weights[2]:.4f}"
)


# ============================================================
# MODEL
# ============================================================

model = CNNAttention(
    num_classes=NUM_CLASSES
).to(
    device
)


print()
print("=" * 70)
print("MODEL")
print("=" * 70)

print(
    model
)


# ============================================================
# LOSS
# ============================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)


# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=5
)


# ============================================================
# TRAINING HISTORY
# ============================================================

history = []

best_accuracy = 0.0

best_epoch = 0

patience_counter = 0


# ============================================================
# TRAINING LOOP
# ============================================================

print()
print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)


for epoch in range(
    NUM_EPOCHS
):

    start_time = time.time()


    # ========================================================
    # TRAIN
    # ========================================================

    model.train()

    train_loss = 0.0

    train_correct = 0

    train_total = 0


    for features, labels in train_loader:

        features = features.to(
            device
        )

        labels = labels.to(
            device
        )


        optimizer.zero_grad()


        outputs = model(
            features
        )


        loss = criterion(
            outputs,
            labels
        )


        loss.backward()


        optimizer.step()


        train_loss += (
            loss.item()
            *
            labels.size(0)
        )


        predictions = torch.argmax(
            outputs,
            dim=1
        )


        train_correct += (
            predictions == labels
        ).sum().item()


        train_total += (
            labels.size(0)
        )


    train_loss /= train_total

    train_accuracy = (
        100.0
        *
        train_correct
        /
        train_total
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    model.eval()

    validation_loss = 0.0

    validation_correct = 0

    validation_total = 0


    with torch.no_grad():

        for features, labels in validation_loader:

            features = features.to(
                device
            )

            labels = labels.to(
                device
            )


            outputs = model(
                features
            )


            loss = criterion(
                outputs,
                labels
            )


            validation_loss += (
                loss.item()
                *
                labels.size(0)
            )


            predictions = torch.argmax(
                outputs,
                dim=1
            )


            validation_correct += (
                predictions == labels
            ).sum().item()


            validation_total += (
                labels.size(0)
            )


    validation_loss /= validation_total

    validation_accuracy = (
        100.0
        *
        validation_correct
        /
        validation_total
    )


    # ========================================================
    # SCHEDULER
    # ========================================================

    scheduler.step(
        validation_accuracy
    )


    # ========================================================
    # CURRENT LEARNING RATE
    # ========================================================

    current_lr = (
        optimizer.param_groups[0]["lr"]
    )


    # ========================================================
    # SAVE HISTORY
    # ========================================================

    history.append(
        {
            "epoch": epoch + 1,

            "train_loss":
                train_loss,

            "validation_loss":
                validation_loss,

            "train_accuracy":
                train_accuracy,

            "validation_accuracy":
                validation_accuracy,

            "learning_rate":
                current_lr
        }
    )


    # ========================================================
    # TIME
    # ========================================================

    epoch_time = (
        time.time()
        -
        start_time
    )


    # ========================================================
    # DISPLAY
    # ========================================================

    print(
        f"Epoch [{epoch + 1:03d}/{NUM_EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {validation_loss:.4f} "
        f"Train Acc: {train_accuracy:.2f}% "
        f"Val Acc: {validation_accuracy:.2f}% "
        f"Time: {epoch_time:.1f}s"
    )


    # ========================================================
    # SAVE BEST MODEL
    # ========================================================

    if validation_accuracy > best_accuracy:

        best_accuracy = (
            validation_accuracy
        )

        best_epoch = (
            epoch + 1
        )

        patience_counter = 0


        torch.save(
            {
                "epoch":
                    epoch + 1,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "validation_accuracy":
                    validation_accuracy,

                "class_names":
                    [
                        "Healthy",
                        "Asthma",
                        "COPD"
                    ]
            },

            os.path.join(
                MODEL_DIR,
                "best_cnn_attention.pth"
            )
        )


        print(
            f"  ✓ Best model saved "
            f"(Val Accuracy: "
            f"{validation_accuracy:.2f}%)"
        )


    else:

        patience_counter += 1


    # ========================================================
    # EARLY STOPPING
    # ========================================================

    if patience_counter >= PATIENCE:

        print()
        print(
            "Early stopping triggered."
        )

        break


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    history
)

history_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "cnn_attention_training_history.csv"
    ),
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("CNN + ATTENTION TRAINING COMPLETED")
print("=" * 70)

print()
print(
    f"Best Validation Accuracy : "
    f"{best_accuracy:.2f}%"
)

print(
    f"Best Epoch               : "
    f"{best_epoch}"
)

print()
print("Best Model:")

print(
    os.path.join(
        MODEL_DIR,
        "best_cnn_attention.pth"
    )
)

print()
print("Training History:")

print(
    os.path.join(
        RESULT_DIR,
        "cnn_attention_training_history.csv"
    )
)