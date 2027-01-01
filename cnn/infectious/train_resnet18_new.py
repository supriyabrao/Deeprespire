import os
import random
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.models import resnet18

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_CSV = r"D:\infectious\train_manifest.csv"
VAL_CSV   = r"D:\infectious\val_manifest.csv"
TEST_CSV  = r"D:\infectious\test_manifest.csv"

MODEL_DIR = r"D:\infectious\models"
RESULT_DIR = r"D:\infectious\resnet18_results"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ------------------------------------------------------------
# MEMORY-SAFE SETTINGS
# ------------------------------------------------------------

BATCH_SIZE = 2
EPOCHS = 30
LEARNING_RATE = 0.0005

NUM_CLASSES = 3
SEED = 42

# Gradient accumulation
ACCUMULATION_STEPS = 4

# Early stopping
EARLY_STOPPING_PATIENCE = 6

# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\n========================================")
print("INFECTIOUS DISEASE - RESNET18")
print("========================================")

print("Device:", device)
print("Batch size:", BATCH_SIZE)
print("Gradient accumulation:", ACCUMULATION_STEPS)

# ============================================================
# DATASET
# ============================================================

class SpectrogramDataset(Dataset):

    def __init__(self, csv_file):

        self.df = pd.read_csv(csv_file)

    def __len__(self):

        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        # ----------------------------------------------------
        # Load spectrogram
        # ----------------------------------------------------

        x = np.load(
            row["spectrogram_path"]
        )

        # ----------------------------------------------------
        # Convert to float32
        # ----------------------------------------------------

        x = np.asarray(
            x,
            dtype=np.float32
        )

        # ----------------------------------------------------
        # Replace invalid values
        # ----------------------------------------------------

        x = np.nan_to_num(
            x,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        # ----------------------------------------------------
        # Normalize each spectrogram
        # ----------------------------------------------------

        mean = x.mean()
        std = x.std()

        if std > 1e-8:

            x = (
                (x - mean) /
                std
            )

        # ----------------------------------------------------
        # [128, 626]
        # ->
        # [1, 128, 626]
        # ----------------------------------------------------

        x = torch.from_numpy(x)

        x = x.unsqueeze(0)

        # ----------------------------------------------------
        # Label
        # ----------------------------------------------------

        y = torch.tensor(
            int(row["label"]),
            dtype=torch.long
        )

        return x, y


# ============================================================
# LOAD DATASETS
# ============================================================

train_dataset = SpectrogramDataset(
    TRAIN_CSV
)

val_dataset = SpectrogramDataset(
    VAL_CSV
)

test_dataset = SpectrogramDataset(
    TEST_CSV
)

train_df = train_dataset.df

print("\nDataset sizes:")
print("Train:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Test:", len(test_dataset))

# ============================================================
# CLASS DISTRIBUTION
# ============================================================

class_counts = (
    train_df["label"]
    .value_counts()
    .sort_index()
)

print("\nTraining class counts:")
print(class_counts)

# ============================================================
# WEIGHTED SAMPLING
# ============================================================

class_weights = (
    1.0 /
    class_counts
)

sample_weights = (
    train_df["label"]
    .map(class_weights)
    .values
)

sample_weights = torch.tensor(
    sample_weights,
    dtype=torch.double
)

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0,
    pin_memory=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)

# ============================================================
# RESNET18
# ============================================================

model = resnet18(
    weights=None
)

# ------------------------------------------------------------
# Convert first layer from RGB to single-channel
# ------------------------------------------------------------

model.conv1 = nn.Conv2d(
    in_channels=1,
    out_channels=64,
    kernel_size=7,
    stride=2,
    padding=3,
    bias=False
)

# ------------------------------------------------------------
# Three-class classifier
# ------------------------------------------------------------

model.fc = nn.Linear(
    model.fc.in_features,
    NUM_CLASSES
)

model = model.to(device)

print("\nModel:")
print("ResNet18")
print("Input channels: 1")
print("Output classes:", NUM_CLASSES)

# ============================================================
# LOSS
# ============================================================

# Class-weighted loss
#
# This is important because:
#
# COVID-19  = 8627
# Pneumonia = 28
# Healthy   = 17
#
# ------------------------------------------------------------

counts_array = np.array(
    [
        class_counts.get(0, 1),
        class_counts.get(1, 1),
        class_counts.get(2, 1)
    ],
    dtype=np.float32
)

loss_weights = (
    1.0 /
    counts_array
)

loss_weights = (
    loss_weights /
    loss_weights.sum()
    * NUM_CLASSES
)

loss_weights = torch.tensor(
    loss_weights,
    dtype=torch.float32,
    device=device
)

print("\nLoss weights:")
print(loss_weights)

criterion = nn.CrossEntropyLoss(
    weight=loss_weights
)

# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(model, loader):

    model.eval()

    all_labels = []
    all_predictions = []

    total_loss = 0.0

    with torch.no_grad():

        for x, y in loader:

            x = x.to(
                device,
                non_blocking=False
            )

            y = y.to(
                device,
                non_blocking=False
            )

            outputs = model(x)

            loss = criterion(
                outputs,
                y
            )

            total_loss += (
                loss.item()
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_labels.extend(
                y.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            # Explicit cleanup
            del x
            del y
            del outputs
            del predictions

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return (
        total_loss / len(loader),
        accuracy,
        precision,
        recall,
        f1,
        all_labels,
        all_predictions
    )


# ============================================================
# TRAINING
# ============================================================

best_f1 = -1.0
best_epoch = 0
patience_counter = 0

history = []

print("\n========================================")
print("TRAINING")
print("========================================")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    optimizer.zero_grad(
        set_to_none=True
    )

    # --------------------------------------------------------
    # Training batches
    # --------------------------------------------------------

    for batch_idx, (x, y) in enumerate(
        train_loader
    ):

        x = x.to(
            device,
            non_blocking=False
        )

        y = y.to(
            device,
            non_blocking=False
        )

        # ----------------------------------------------------
        # Forward pass
        # ----------------------------------------------------

        outputs = model(x)

        loss = criterion(
            outputs,
            y
        )

        # ----------------------------------------------------
        # Gradient accumulation
        # ----------------------------------------------------

        loss = (
            loss /
            ACCUMULATION_STEPS
        )

        loss.backward()

        # ----------------------------------------------------
        # Update weights
        # ----------------------------------------------------

        if (
            (batch_idx + 1)
            % ACCUMULATION_STEPS == 0
        ):

            optimizer.step()

            optimizer.zero_grad(
                set_to_none=True
            )

        running_loss += (
            loss.item()
            * ACCUMULATION_STEPS
        )

        # ----------------------------------------------------
        # Memory cleanup
        # ----------------------------------------------------

        del x
        del y
        del outputs
        del loss

    # --------------------------------------------------------
    # Handle remaining accumulated gradients
    # --------------------------------------------------------

    if (
        len(train_loader)
        % ACCUMULATION_STEPS != 0
    ):

        optimizer.step()

        optimizer.zero_grad(
            set_to_none=True
        )

    # --------------------------------------------------------
    # Training loss
    # --------------------------------------------------------

    train_loss = (
        running_loss /
        len(train_loader)
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    (
        val_loss,
        val_acc,
        val_precision,
        val_recall,
        val_f1,
        _,
        _
    ) = evaluate(
        model,
        val_loader
    )

    # --------------------------------------------------------
    # Scheduler
    # --------------------------------------------------------

    scheduler.step(
        val_f1
    )

    current_lr = (
        optimizer.param_groups[0]["lr"]
    )

    print(
        f"Epoch [{epoch+1:02d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f} | "
        f"Val Precision: {val_precision:.4f} | "
        f"Val Recall: {val_recall:.4f} | "
        f"Val F1: {val_f1:.4f} | "
        f"LR: {current_lr:.6f}"
    )

    # --------------------------------------------------------
    # Save history
    # --------------------------------------------------------

    history.append(
        {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_precision": val_precision,
            "val_recall": val_recall,
            "val_macro_f1": val_f1,
            "learning_rate": current_lr
        }
    )

    # --------------------------------------------------------
    # Best model
    # --------------------------------------------------------

    if val_f1 > best_f1:

        best_f1 = val_f1
        best_epoch = epoch + 1
        patience_counter = 0

        torch.save(
            model.state_dict(),
            os.path.join(
                MODEL_DIR,
                "infectious_resnet18_best.pth"
            )
        )

        print(
            "  -> Best model saved"
        )

    else:

        patience_counter += 1

    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    if (
        patience_counter
        >= EARLY_STOPPING_PATIENCE
    ):

        print(
            "\nEarly stopping triggered."
        )

        break

    # --------------------------------------------------------
    # Explicit garbage collection
    # --------------------------------------------------------

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    history
)

history_path = os.path.join(
    RESULT_DIR,
    "resnet18_training_history.csv"
)

history_df.to_csv(
    history_path,
    index=False
)

# ============================================================
# BEST MODEL INFORMATION
# ============================================================

print("\n========================================")
print("BEST RESNET18 MODEL")
print("========================================")

print(
    "Best epoch:",
    best_epoch
)

print(
    f"Best validation Macro F1: "
    f"{best_f1:.4f}"
)

# ============================================================
# LOAD BEST MODEL
# ============================================================

best_model_path = os.path.join(
    MODEL_DIR,
    "infectious_resnet18_best.pth"
)

model.load_state_dict(
    torch.load(
        best_model_path,
        map_location=device,
        weights_only=True
    )
)

# ============================================================
# FINAL TEST
# ============================================================

print("\n========================================")
print("FINAL RESNET18 TEST")
print("========================================")

(
    test_loss,
    test_acc,
    test_precision,
    test_recall,
    test_f1,
    y_true,
    y_pred
) = evaluate(
    model,
    test_loader
)

# ============================================================
# RESULTS
# ============================================================

print(
    f"\nTest Loss    : {test_loss:.4f}"
)

print(
    f"Accuracy     : {test_acc:.4f}"
)

print(
    f"Precision    : {test_precision:.4f}"
)

print(
    f"Recall       : {test_recall:.4f}"
)

print(
    f"Macro F1     : {test_f1:.4f}"
)

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

class_names = [
    "Healthy",
    "Pneumonia",
    "COVID-19"
]

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
)

print(
    "\n========================================"
)

print(
    "CLASSIFICATION REPORT"
)

print(
    "========================================\n"
)

print(report)

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1, 2]
)

print(
    "\n========================================"
)

print(
    "CONFUSION MATRIX"
)

print(
    "========================================\n"
)

print(cm)

# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)

cm_path = os.path.join(
    RESULT_DIR,
    "resnet18_confusion_matrix.csv"
)

cm_df.to_csv(
    cm_path
)

# ============================================================
# SAVE METRICS
# ============================================================

metrics_df = pd.DataFrame(
    [
        {
            "model": "ResNet18",
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "test_accuracy": test_acc,
            "test_precision_macro": test_precision,
            "test_recall_macro": test_recall,
            "test_macro_f1": test_f1,
            "test_loss": test_loss
        }
    ]
)

metrics_path = os.path.join(
    RESULT_DIR,
    "resnet18_metrics.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)

# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

test_result_df = test_dataset.df.copy()

test_result_df["true_label"] = y_true

test_result_df["predicted_label"] = y_pred

test_result_df["true_disease"] = (
    test_result_df["true_label"]
    .map(
        {
            0: "Healthy",
            1: "Pneumonia",
            2: "COVID-19"
        }
    )
)

test_result_df["predicted_disease"] = (
    test_result_df["predicted_label"]
    .map(
        {
            0: "Healthy",
            1: "Pneumonia",
            2: "COVID-19"
        }
    )
)

predictions_path = os.path.join(
    RESULT_DIR,
    "resnet18_test_predictions.csv"
)

test_result_df.to_csv(
    predictions_path,
    index=False
)

# ============================================================
# FINAL SUMMARY
# ============================================================

print(
    "\n========================================"
)

print(
    "RESNET18 TRAINING COMPLETE"
)

print(
    "========================================"
)

print(
    "\nBest Epoch:",
    best_epoch
)

print(
    f"Best Validation Macro F1: "
    f"{best_f1:.4f}"
)

print(
    "\nFinal Test Performance:"
)

print(
    f"Accuracy    : {test_acc:.4f}"
)

print(
    f"Precision   : {test_precision:.4f}"
)

print(
    f"Recall      : {test_recall:.4f}"
)

print(
    f"Macro F1    : {test_f1:.4f}"
)

print(
    "\nSaved files:"
)

print(
    best_model_path
)

print(
    history_path
)

print(
    metrics_path
)

print(
    cm_path
)

print(
    predictions_path
)

print(
    "\n========================================"
)