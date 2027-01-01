import os
import time
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"

PLEURAL_DATASET = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "pleural"
)

FEATURE_ROOT = os.path.join(
    PLEURAL_DATASET,
    "logmel_features"
)

MODEL_ROOT = os.path.join(
    PROJECT_ROOT,
    "models",
    "pleural",
    "cnn"
)

RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "results",
    "Pleural",
    "CNN"
)

os.makedirs(
    MODEL_ROOT,
    exist_ok=True
)

os.makedirs(
    RESULT_ROOT,
    exist_ok=True
)


# ============================================================
# FILES
# ============================================================

TRAIN_CSV = os.path.join(
    PLEURAL_DATASET,
    "train_logmel_manifest.csv"
)

VAL_CSV = os.path.join(
    PLEURAL_DATASET,
    "validation_logmel_manifest.csv"
)


BEST_MODEL_PATH = os.path.join(
    MODEL_ROOT,
    "best_cnn_pleural.pth"
)

HISTORY_PATH = os.path.join(
    RESULT_ROOT,
    "cnn_pleural_training_history.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 32

NUM_EPOCHS = 100

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-4

PATIENCE = 10

NUM_CLASSES = 2

INPUT_HEIGHT = 128

INPUT_WIDTH = 63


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
print("PLEURAL CNN TRAINING")
print("=" * 70)

print()
print(
    "Device :",
    DEVICE
)

print(
    "Project Root :",
    PROJECT_ROOT
)

print(
    "Dataset Root :",
    PLEURAL_DATASET
)

print(
    "Feature Root :",
    FEATURE_ROOT
)


# ============================================================
# CLASS MAPPING
# ============================================================

CLASS_NAMES = [
    "Normal",
    "Pleural_abnormality"
]

CLASS_TO_INDEX = {
    "Normal": 0,
    "Pleural_abnormality": 1
}


# ============================================================
# DATASET
# ============================================================

class PleuralLogMelDataset(
    Dataset
):

    def __init__(
        self,
        csv_path
    ):

        self.df = pd.read_csv(
            csv_path
        )

        self.labels = []

        for label in self.df[
            "target"
        ]:

            if label not in CLASS_TO_INDEX:

                raise ValueError(
                    f"Unknown label: {label}"
                )

            self.labels.append(
                CLASS_TO_INDEX[label]
            )


    def __len__(
        self
    ):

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


        feature_path = os.path.join(
            FEATURE_ROOT,
            str(
                row[
                    "feature_path"
                ]
            )
        )


        feature = np.load(
            feature_path
        )


        if feature.shape != (
            INPUT_HEIGHT,
            INPUT_WIDTH
        ):

            raise ValueError(
                f"Invalid feature shape "
                f"{feature.shape} at "
                f"{feature_path}"
            )


        feature = feature.astype(
            np.float32
        )


        # ----------------------------------------------------
        # CNN input:
        # [1, 128, 63]
        # ----------------------------------------------------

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
# LOAD DATASETS
# ============================================================

train_dataset = PleuralLogMelDataset(
    TRAIN_CSV
)

val_dataset = PleuralLogMelDataset(
    VAL_CSV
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


# ============================================================
# DISTRIBUTIONS
# ============================================================

train_distribution = (
    train_dataset.df[
        "target"
    ].value_counts()
)

val_distribution = (
    val_dataset.df[
        "target"
    ].value_counts()
)


print()
print(
    "Training Distribution:"
)

print(
    train_distribution
)


print()
print(
    "Validation Distribution:"
)

print(
    val_distribution
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

train_counts = np.array([

    train_distribution.get(
        "Normal",
        0
    ),

    train_distribution.get(
        "Pleural_abnormality",
        0
    )

], dtype=np.float32)


class_weights = (
    train_counts.sum()
    /
    (
        NUM_CLASSES
        *
        train_counts
    )
)


print()
print(
    "Class Weights:"
)

print(
    "Normal              :",
    round(
        float(class_weights[0]),
        4
    )
)

print(
    "Pleural_abnormality :",
    round(
        float(class_weights[1]),
        4
    )
)


# ============================================================
# DATALOADERS
# ============================================================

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


# ============================================================
# CNN MODEL
# ============================================================

class PleuralCNN(
    nn.Module
):

    def __init__(
        self
    ):

        super().__init__()


        self.features = nn.Sequential(

            # ------------------------------------------------
            # Block 1
            # ------------------------------------------------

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


            # ------------------------------------------------
            # Block 2
            # ------------------------------------------------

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


            # ------------------------------------------------
            # Block 3
            # ------------------------------------------------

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
            ),


            # ------------------------------------------------
            # Block 4
            # ------------------------------------------------

            nn.Conv2d(
                128,
                256,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(
                256
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.MaxPool2d(
                2
            )

        )


        self.global_pool = (
            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )


        self.dropout = nn.Dropout(
            p=0.4
        )


        self.classifier = nn.Linear(
            256,
            NUM_CLASSES
        )


    def forward(
        self,
        x
    ):

        x = self.features(
            x
        )

        x = self.global_pool(
            x
        )

        x = torch.flatten(
            x,
            1
        )

        x = self.dropout(
            x
        )

        x = self.classifier(
            x
        )

        return x


# ============================================================
# CREATE MODEL
# ============================================================

model = PleuralCNN().to(
    DEVICE
)


print()
print(
    "Model:"
)

print(
    model
)


# ============================================================
# LOSS
# ============================================================

weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)


criterion = nn.CrossEntropyLoss(
    weight=weights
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
# SCHEDULER
# ============================================================

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="max",

    factor=0.5,

    patience=3
)


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_one_epoch():

    model.train()

    running_loss = 0.0

    correct = 0

    total = 0


    for inputs, labels in train_loader:

        inputs = inputs.to(
            DEVICE
        )

        labels = labels.to(
            DEVICE
        )


        optimizer.zero_grad()


        outputs = model(
            inputs
        )


        loss = criterion(
            outputs,
            labels
        )


        loss.backward()


        optimizer.step()


        running_loss += (
            loss.item()
            *
            inputs.size(0)
        )


        predictions = torch.argmax(
            outputs,
            dim=1
        )


        correct += (
            predictions == labels
        ).sum().item()


        total += labels.size(
            0
        )


    epoch_loss = (
        running_loss
        /
        total
    )


    epoch_accuracy = (
        correct
        /
        total
    )


    return (
        epoch_loss,
        epoch_accuracy
    )


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def validate():

    model.eval()

    running_loss = 0.0

    correct = 0

    total = 0


    with torch.no_grad():

        for inputs, labels in val_loader:

            inputs = inputs.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )


            outputs = model(
                inputs
            )


            loss = criterion(
                outputs,
                labels
            )


            running_loss += (
                loss.item()
                *
                inputs.size(0)
            )


            predictions = torch.argmax(
                outputs,
                dim=1
            )


            correct += (
                predictions == labels
            ).sum().item()


            total += labels.size(
                0
            )


    epoch_loss = (
        running_loss
        /
        total
    )


    epoch_accuracy = (
        correct
        /
        total
    )


    return (
        epoch_loss,
        epoch_accuracy
    )


# ============================================================
# TRAINING LOOP
# ============================================================

history = []

best_val_accuracy = -1.0

best_epoch = 0

epochs_without_improvement = 0


print()
print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)


for epoch in range(
    1,
    NUM_EPOCHS + 1
):

    start_time = time.time()


    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    train_loss, train_acc = (
        train_one_epoch()
    )


    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    val_loss, val_acc = (
        validate()
    )


    # --------------------------------------------------------
    # Scheduler
    # --------------------------------------------------------

    scheduler.step(
        val_acc
    )


    elapsed = (
        time.time()
        -
        start_time
    )


    # --------------------------------------------------------
    # Save history
    # --------------------------------------------------------

    history.append({

        "epoch":
            epoch,

        "train_loss":
            train_loss,

        "val_loss":
            val_loss,

        "train_accuracy":
            train_acc,

        "val_accuracy":
            val_acc,

        "learning_rate":
            optimizer.param_groups[0][
                "lr"
            ],

        "time_sec":
            elapsed

    })


    print(
        f"Epoch [{epoch:03d}/{NUM_EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Train Acc: {train_acc * 100:.2f}% "
        f"Val Acc: {val_acc * 100:.2f}% "
        f"Time: {elapsed:.1f}s"
    )


    # --------------------------------------------------------
    # Best model
    # --------------------------------------------------------

    if val_acc > best_val_accuracy:

        best_val_accuracy = val_acc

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

            "class_names":
                CLASS_NAMES,

            "class_to_index":
                CLASS_TO_INDEX,

            "input_shape":
                (
                    1,
                    INPUT_HEIGHT,
                    INPUT_WIDTH
                )

        }, BEST_MODEL_PATH)


        print(
            f"✓ Best model saved "
            f"(Val Accuracy: "
            f"{best_val_accuracy * 100:.2f}%)"
        )


    else:

        epochs_without_improvement += 1


    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    if (
        epochs_without_improvement
        >=
        PATIENCE
    ):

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
    HISTORY_PATH,
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("=" * 70)
print("TRAINING COMPLETED")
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
    BEST_MODEL_PATH
)


print()
print(
    "Training History:"
)

print(
    HISTORY_PATH
)


print()
print(
    "IMPORTANT:"
)

print(
    "The test set has NOT been used during training."
)

print(
    "Use the separate evaluation script for final test performance."
)