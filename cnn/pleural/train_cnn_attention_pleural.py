import os
import time
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    cohen_kappa_score
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"

DATASET_ROOT = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "pleural"
)

FEATURE_ROOT = os.path.join(
    DATASET_ROOT,
    "logmel_features"
)

TRAIN_CSV = os.path.join(
    DATASET_ROOT,
    "train_logmel_manifest.csv"
)

VAL_CSV = os.path.join(
    DATASET_ROOT,
    "validation_logmel_manifest.csv"
)

MODEL_ROOT = os.path.join(
    PROJECT_ROOT,
    "models",
    "pleural",
    "cnn_attention"
)

RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "results",
    "Pleural",
    "CNN_Attention"
)

os.makedirs(
    MODEL_ROOT,
    exist_ok=True
)

os.makedirs(
    RESULT_ROOT,
    exist_ok=True
)


MODEL_PATH = os.path.join(
    MODEL_ROOT,
    "best_cnn_attention_pleural.pth"
)

HISTORY_PATH = os.path.join(
    RESULT_ROOT,
    "cnn_attention_pleural_training_history.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

TARGET_SR = 16000

N_MELS = 128

EXPECTED_TIME = 63

BATCH_SIZE = 32

EPOCHS = 100

LEARNING_RATE = 0.001

WEIGHT_DECAY = 1e-4

PATIENCE = 10

NUM_CLASSES = 2

CLASS_NAMES = [
    "Normal",
    "Pleural_abnormality"
]

CLASS_TO_INDEX = {
    "Normal": 0,
    "Pleural_abnormality": 1
}


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


print()
print("=" * 70)
print("PLEURAL CNN-ATTENTION TRAINING")
print("=" * 70)

print()
print("Device :", DEVICE)

print()
print("Project Root :", PROJECT_ROOT)

print("Dataset Root :", DATASET_ROOT)

print("Feature Root :", FEATURE_ROOT)


# ============================================================
# FILE CHECKS
# ============================================================

print()
print("Training CSV:")
print(TRAIN_CSV)
print("Exists :", os.path.exists(TRAIN_CSV))

print()
print("Validation CSV:")
print(VAL_CSV)
print("Exists :", os.path.exists(VAL_CSV))


if not os.path.exists(TRAIN_CSV):
    raise FileNotFoundError(
        f"Training CSV not found:\n{TRAIN_CSV}"
    )

if not os.path.exists(VAL_CSV):
    raise FileNotFoundError(
        f"Validation CSV not found:\n{VAL_CSV}"
    )


# ============================================================
# DATASET
# ============================================================

class PleuralLogMelDataset(Dataset):

    def __init__(
        self,
        csv_path,
        split_name
    ):

        self.df = pd.read_csv(
            csv_path
        )

        self.split_name = split_name

        if "split" in self.df.columns:

            expected_split = split_name

            invalid = self.df[
                self.df["split"].astype(str)
                != expected_split
            ]

            if len(invalid) > 0:

                raise ValueError(
                    f"{split_name} manifest contains "
                    f"incorrect split values."
                )

        self.labels = []

        for label in self.df["target"]:

            if label not in CLASS_TO_INDEX:

                raise ValueError(
                    f"Unknown target label: {label}"
                )

            self.labels.append(
                CLASS_TO_INDEX[label]
            )


    def __len__(self):

        return len(self.df)


    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[index]

        feature_path = os.path.join(
            FEATURE_ROOT,
            str(row["feature_path"])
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


        if feature.shape != (
            N_MELS,
            EXPECTED_TIME
        ):

            raise ValueError(
                f"Unexpected feature shape "
                f"{feature.shape}\n"
                f"Expected: "
                f"({N_MELS}, {EXPECTED_TIME})\n"
                f"{feature_path}"
            )


        feature = feature.astype(
            np.float32
        )


        # [128, 63]
        #
        # →
        #
        # [1, 128, 63]

        feature = np.expand_dims(
            feature,
            axis=0
        )


        feature = torch.tensor(
            feature,
            dtype=torch.float32
        )


        label = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )


        return feature, label


# ============================================================
# LOAD DATA
# ============================================================

train_dataset = PleuralLogMelDataset(
    TRAIN_CSV,
    "train"
)

val_dataset = PleuralLogMelDataset(
    VAL_CSV,
    "validation"
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


print()
print(
    "Training Samples   :",
    len(train_dataset)
)

print(
    "Validation Samples :",
    len(val_dataset)
)


print()
print("Training Distribution:")
print(
    train_dataset.df[
        "target"
    ].value_counts()
)


print()
print("Validation Distribution:")
print(
    val_dataset.df[
        "target"
    ].value_counts()
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

train_counts = (
    train_dataset.df[
        "target"
    ].value_counts()
)


normal_count = train_counts[
    "Normal"
]

pleural_count = train_counts[
    "Pleural_abnormality"
]

total_count = (
    normal_count
    +
    pleural_count
)


normal_weight = (
    total_count
    /
    (
        2
        *
        normal_count
    )
)


pleural_weight = (
    total_count
    /
    (
        2
        *
        pleural_count
    )
)


class_weights = torch.tensor(
    [
        normal_weight,
        pleural_weight
    ],
    dtype=torch.float32
).to(DEVICE)


print()
print("Class Weights:")

print(
    "Normal              :",
    f"{normal_weight:.4f}"
)

print(
    "Pleural_abnormality :",
    f"{pleural_weight:.4f}"
)


# ============================================================
# CNN-ATTENTION MODEL
# ============================================================

class PleuralCNNAttention(
    nn.Module
):

    def __init__(
        self
    ):

        super().__init__()


        # ----------------------------------------------------
        # CNN FEATURE EXTRACTOR
        # ----------------------------------------------------

        self.cnn = nn.Sequential(

            nn.Conv2d(
                1,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(
                32
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.MaxPool2d(
                2
            ),


            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(
                64
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.MaxPool2d(
                2
            ),


            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(
                128
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.MaxPool2d(
                2
            )

        )


        # ----------------------------------------------------
        # CNN OUTPUT
        #
        # Input:
        #
        # 128 × 63
        #
        # After 3 pooling operations:
        #
        # 16 × 7
        #
        # Output:
        #
        # 128 × 16 × 7
        #
        # Temporal sequence:
        #
        # 7 time steps
        #
        # Feature dimension:
        #
        # 128 × 16 = 2048
        # ----------------------------------------------------

        self.feature_dimension = (
            128 * 16
        )


        # ----------------------------------------------------
        # ATTENTION
        #
        # Each temporal position receives
        # a learned attention score.
        # ----------------------------------------------------

        self.attention = nn.Sequential(

            nn.Linear(
                self.feature_dimension,
                256
            ),

            nn.Tanh(),

            nn.Linear(
                256,
                1
            )

        )


        # ----------------------------------------------------
        # CLASSIFIER
        # ----------------------------------------------------

        self.dropout = nn.Dropout(
            0.4
        )


        self.classifier = nn.Linear(
            self.feature_dimension,
            NUM_CLASSES
        )


    def forward(
        self,
        x
    ):

        # ----------------------------------------------------
        # CNN
        # ----------------------------------------------------

        x = self.cnn(x)


        # [B, C, M, T]


        batch_size = x.size(0)

        channels = x.size(1)

        mel_bins = x.size(2)

        time_steps = x.size(3)


        # ----------------------------------------------------
        # TEMPORAL SEQUENCE
        #
        # [B, C, M, T]
        #
        # →
        #
        # [B, T, C*M]
        # ----------------------------------------------------

        x = x.permute(
            0,
            3,
            1,
            2
        )


        x = x.contiguous().view(
            batch_size,
            time_steps,
            channels * mel_bins
        )


        # ----------------------------------------------------
        # ATTENTION SCORES
        # ----------------------------------------------------

        attention_scores = self.attention(
            x
        )


        # [B, T, 1]


        attention_weights = torch.softmax(
            attention_scores,
            dim=1
        )


        # ----------------------------------------------------
        # WEIGHTED TEMPORAL REPRESENTATION
        # ----------------------------------------------------

        weighted_features = (
            x
            *
            attention_weights
        )


        representation = torch.sum(
            weighted_features,
            dim=1
        )


        # ----------------------------------------------------
        # CLASSIFIER
        # ----------------------------------------------------

        representation = self.dropout(
            representation
        )


        output = self.classifier(
            representation
        )


        return output


# ============================================================
# CREATE MODEL
# ============================================================

model = PleuralCNNAttention().to(
    DEVICE
)


print()
print("Model:")
print(model)


# ============================================================
# LOSS
# ============================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# TRAINING HISTORY
# ============================================================

history = []

best_val_accuracy = -np.inf

best_epoch = 0

epochs_without_improvement = 0


# ============================================================
# TRAINING LOOP
# ============================================================

print()
print("=" * 70)
print("STARTING CNN-ATTENTION TRAINING")
print("=" * 70)


for epoch in range(
    1,
    EPOCHS + 1
):

    epoch_start = time.time()


    # ========================================================
    # TRAIN
    # ========================================================

    model.train()


    train_loss = 0.0

    train_predictions = []

    train_targets = []


    for inputs, targets in train_loader:

        inputs = inputs.to(
            DEVICE,
            non_blocking=True
        )

        targets = targets.to(
            DEVICE,
            non_blocking=True
        )


        optimizer.zero_grad()


        outputs = model(
            inputs
        )


        loss = criterion(
            outputs,
            targets
        )


        loss.backward()


        optimizer.step()


        train_loss += (
            loss.item()
            *
            inputs.size(0)
        )


        predictions = torch.argmax(
            outputs,
            dim=1
        )


        train_predictions.extend(
            predictions.detach()
            .cpu()
            .numpy()
        )


        train_targets.extend(
            targets.detach()
            .cpu()
            .numpy()
        )


    train_loss /= len(
        train_dataset
    )


    train_accuracy = accuracy_score(
        train_targets,
        train_predictions
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    model.eval()


    val_loss = 0.0

    val_predictions = []

    val_targets = []


    with torch.no_grad():

        for inputs, targets in val_loader:

            inputs = inputs.to(
                DEVICE,
                non_blocking=True
            )

            targets = targets.to(
                DEVICE,
                non_blocking=True
            )


            outputs = model(
                inputs
            )


            loss = criterion(
                outputs,
                targets
            )


            val_loss += (
                loss.item()
                *
                inputs.size(0)
            )


            predictions = torch.argmax(
                outputs,
                dim=1
            )


            val_predictions.extend(
                predictions.cpu()
                .numpy()
            )


            val_targets.extend(
                targets.cpu()
                .numpy()
            )


    val_loss /= len(
        val_dataset
    )


    val_accuracy = accuracy_score(
        val_targets,
        val_predictions
    )


    val_balanced_accuracy = (
        balanced_accuracy_score(
            val_targets,
            val_predictions
        )
    )


    val_f1 = f1_score(
        val_targets,
        val_predictions,
        average="weighted",
        zero_division=0
    )


    val_mcc = matthews_corrcoef(
        val_targets,
        val_predictions
    )


    val_kappa = cohen_kappa_score(
        val_targets,
        val_predictions
    )


    epoch_time = (
        time.time()
        -
        epoch_start
    )


    # ========================================================
    # SAVE HISTORY
    # ========================================================

    history.append({

        "epoch":
            epoch,

        "train_loss":
            train_loss,

        "val_loss":
            val_loss,

        "train_accuracy":
            train_accuracy,

        "val_accuracy":
            val_accuracy,

        "val_balanced_accuracy":
            val_balanced_accuracy,

        "val_f1_weighted":
            val_f1,

        "val_MCC":
            val_mcc,

        "val_Cohen_Kappa":
            val_kappa,

        "epoch_time_sec":
            epoch_time

    })


    # ========================================================
    # PRINT
    # ========================================================

    print(
        f"Epoch [{epoch:03d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Train Acc: {train_accuracy * 100:.2f}% "
        f"Val Acc: {val_accuracy * 100:.2f}% "
        f"Time: {epoch_time:.1f}s"
    )


    # ========================================================
    # BEST MODEL
    # ========================================================

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = (
            val_accuracy
        )

        best_epoch = epoch

        epochs_without_improvement = 0


        torch.save({

            "epoch":
                epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "best_val_accuracy":
                best_val_accuracy,

            "val_balanced_accuracy":
                val_balanced_accuracy,

            "val_f1_weighted":
                val_f1,

            "val_MCC":
                val_mcc,

            "class_names":
                CLASS_NAMES

        }, MODEL_PATH)


        print(
            f"✓ Best model saved "
            f"(Val Accuracy: "
            f"{best_val_accuracy * 100:.2f}%)"
        )


    else:

        epochs_without_improvement += 1


    # ========================================================
    # EARLY STOPPING
    # ========================================================

    if (
        epochs_without_improvement
        >= PATIENCE
    ):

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
    HISTORY_PATH,
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("=" * 70)
print("CNN-ATTENTION TRAINING COMPLETED")
print("=" * 70)


print()
print(
    "Best Validation Accuracy :",
    f"{best_val_accuracy * 100:.2f}%"
)

print(
    "Best Epoch               :",
    best_epoch
)


print()
print(
    "Best Model:"
)

print(
    MODEL_PATH
)


print()
print(
    "Training History:"
)

print(
    HISTORY_PATH
)


print()
print("IMPORTANT:")
print(
    "Test set has NOT been used."
)

print(
    "Evaluate the saved best checkpoint "
    "using a separate test-evaluation script."
)