import torch

from cnn_bilstm_model import CNNBiLSTM


print("=" * 60)
print("TESTING CNN + BiLSTM MODEL")
print("=" * 60)


model = CNNBiLSTM(
    num_classes=3
)


print()
print(model)


# ------------------------------------------------------------
# Dummy Log-Mel input
# ------------------------------------------------------------

x = torch.randn(
    4,
    1,
    128,
    128
)


print()
print("Input Shape :", x.shape)


# ------------------------------------------------------------
# Forward pass
# ------------------------------------------------------------

with torch.no_grad():

    output = model(x)


print(
    "Output Shape:",
    output.shape
)


# ------------------------------------------------------------
# Expected
# ------------------------------------------------------------

assert output.shape == (
    4,
    3
)


print()
print("Model Test PASSED")
print("=" * 60)
"""
============================================================
LUNGBEAT-DLBEA
CNN + BiLSTM TRAINER
============================================================

Author : Supriya Rao

Uses the same train/validation split as SVM and DLBEA.

Classes:
    Healthy
    Asthma
    COPD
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

from cnn_bilstm_model import CNNBiLSTM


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
TRAIN_CSV = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "train.csv"
)

VALID_CSV = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "validation.csv"
)

FEATURE_ROOT = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "logmel"
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models",
    "cnn_bilstm"
)

RESULT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "CNN_BiLSTM"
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
# SETTINGS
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
print("CNN + BiLSTM TRAINING")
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
                f"Feature not found:\n"
                f"{feature_path}"
            )

        feature = np.load(
            feature_path
        )

        # Expected shape:
        # 128 × 128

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

        # CNN expects:
        # Channel × Height × Width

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
# LOAD DATA
# ============================================================

print()
print("=" * 70)
print("LOADING DATASETS")
print("=" * 70)


train_dataset = LogMelDataset(
    TRAIN_CSV,
    FEATURE_ROOT
)

valid_dataset = LogMelDataset(
    VALID_CSV,
    FEATURE_ROOT
)


print()
print(
    "Training Samples   :",
    len(train_dataset)
)

print(
    "Validation Samples :",
    len(valid_dataset)
)


# ============================================================
# VERIFY SPLIT
# ============================================================

train_df = pd.read_csv(
    TRAIN_CSV
)

valid_df = pd.read_csv(
    VALID_CSV
)


print()
print("Training Distribution:")
print(
    train_df["label"].value_counts()
)

print()
print("Validation Distribution:")
print(
    valid_df["label"].value_counts()
)


# ============================================================
# DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

valid_loader = DataLoader(
    valid_dataset,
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

model = CNNBiLSTM(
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
# SCHEDULER
# ============================================================

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=5
)


# ============================================================
# HISTORY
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

        for features, labels in valid_loader:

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


    validation_loss /= (
        validation_total
    )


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
    # SAVE HISTORY
    # ========================================================

    current_lr = (
        optimizer.param_groups[0]["lr"]
    )


    epoch_time = (
        time.time()
        -
        start_time
    )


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
    # BEST MODEL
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
                "best_cnn_bilstm.pth"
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
# SAVE HISTORY
# ============================================================

history_df = pd.DataFrame(
    history
)

history_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "cnn_bilstm_training_history.csv"
    ),
    index=False
)


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("CNN + BiLSTM TRAINING COMPLETED")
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
print(
    "Best Model:"
)

print(
    os.path.join(
        MODEL_DIR,
        "best_cnn_bilstm.pth"
    )
)

print()
print(
    "Training History:"
)

print(
    os.path.join(
        RESULT_DIR,
        "cnn_bilstm_training_history.csv"
    )
)