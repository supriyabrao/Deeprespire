import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    cohen_kappa_score
)

# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PROJECT_ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"

DATASET_ROOT = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "restrictive",
    "bracets_ild_v2"
)

MANIFEST_PATH = os.path.join(
    DATASET_ROOT,
    "bracets_ild_v2_logmel_manifest.csv"
)

FOLDS_PATH = os.path.join(
    DATASET_ROOT,
    "bracets_ild_v2_subject_folds.csv"
)

FEATURE_ROOT = os.path.join(
    DATASET_ROOT,
    "logmel_features"
)

MODEL_ROOT = os.path.join(
    PROJECT_ROOT,
    "models",
    "restrictive",
    "BRACETS_ILD",
    "CNN_Attention"
)

RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "results",
    "Restrictive",
    "BRACETS_ILD",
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

# ============================================================
# TRAINING PARAMETERS
# ============================================================

BATCH_SIZE = 64
EPOCHS = 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 8

NUM_CLASSES = 2

N_MELS = 64
EXPECTED_TIME = 126

CLASS_NAMES = [
    "Healthy",
    "ILD"
]

CLASS_TO_INDEX = {
    "Healthy": 0,
    "ILD": 1
}

# ============================================================
# HEADER
# ============================================================

print()
print("=" * 80)
print("BRACETS ILD — CNN-ATTENTION")
print("=" * 80)

print()
print("Device       :", DEVICE)
print("Dataset Root :", DATASET_ROOT)
print("Feature Root :", FEATURE_ROOT)
print("Manifest     :", MANIFEST_PATH)
print("Folds        :", FOLDS_PATH)

# ============================================================
# CHECK FILES
# ============================================================

if not os.path.exists(MANIFEST_PATH):
    raise FileNotFoundError(
        f"Manifest not found:\n{MANIFEST_PATH}"
    )

if not os.path.exists(FOLDS_PATH):
    raise FileNotFoundError(
        f"Fold file not found:\n{FOLDS_PATH}"
    )

# ============================================================
# DATASET
# ============================================================

class BRACETSLogMelDataset(Dataset):

    def __init__(self, dataframe):

        self.df = dataframe.reset_index(
            drop=True
        )

        self.labels = []

        for label in self.df["diagnosis"]:

            if label not in CLASS_TO_INDEX:

                raise ValueError(
                    f"Unknown diagnosis: {label}"
                )

            self.labels.append(
                CLASS_TO_INDEX[label]
            )

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        feature_path = row["feature_path"]

        if not os.path.exists(feature_path):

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
                f"Unexpected feature shape: "
                f"{feature.shape}\n"
                f"Expected: "
                f"({N_MELS}, {EXPECTED_TIME})\n"
                f"{feature_path}"
            )

        feature = feature.astype(
            np.float32
        )

        # [64, 126]
        # ->
        # [1, 64, 126]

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
# CNN-ATTENTION MODEL
# ============================================================

class CNNAttention(nn.Module):

    def __init__(self):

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
        # BRACETS INPUT
        #
        # 64 × 126
        #
        # After pooling:
        #
        # 32 × 63
        # 16 × 31
        #  8 × 15
        #
        # CNN output:
        #
        # 128 × 8 × 15
        #
        # Temporal sequence:
        #
        # 15 time steps
        #
        # Feature dimension:
        #
        # 128 × 8 = 1024
        # ----------------------------------------------------

        self.feature_dimension = 128 * 8

        # ----------------------------------------------------
        # ATTENTION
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

    def forward(self, x):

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
        # ->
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
            x *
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
# LOAD MANIFEST AND FOLDS
# ============================================================

manifest = pd.read_csv(
    MANIFEST_PATH
)

folds = pd.read_csv(
    FOLDS_PATH
)

manifest["subject_id"] = (
    manifest["subject_id"]
    .astype(str)
    .str.zfill(2)
)

folds["SubjectID"] = (
    folds["SubjectID"]
    .astype(str)
    .str.zfill(2)
)

# ============================================================
# DATASET SUMMARY
# ============================================================

print()
print("=" * 80)
print("DATASET")
print("=" * 80)

print()
print(
    "Total LungBeats:",
    len(manifest)
)

print(
    "Subjects:",
    manifest["subject_id"].nunique()
)

print()
print(
    manifest["diagnosis"].value_counts()
)

# ============================================================
# FIVE-FOLD TRAINING
# ============================================================

summary = []

for fold in range(1, 6):

    print()
    print("=" * 80)
    print(
        f"BRACETS CNN-ATTENTION — FOLD {fold}"
    )
    print("=" * 80)

    fold_column = f"Fold{fold}"

    # BRACETS fold CSV contains Train/Test assignments only.
    # Create validation subjects from the training subjects at subject level.
    fold_train_rows = folds[
        folds[fold_column] == "Train"
    ].copy()

    test_subjects = folds[
        folds[fold_column] == "Test"
    ]["SubjectID"].tolist()

    train_subjects, validation_subjects = train_test_split(
        fold_train_rows["SubjectID"].tolist(),
        test_size=0.20,
        random_state=42 + fold,
        stratify=fold_train_rows["label"].tolist()
    )

    train_subjects = sorted(train_subjects)
    validation_subjects = sorted(validation_subjects)
    test_subjects = sorted(test_subjects)

    train_df = manifest[
        manifest["subject_id"].isin(
            train_subjects
        )
    ].copy()

    val_df = manifest[
        manifest["subject_id"].isin(
            validation_subjects
        )
    ].copy()

    test_df = manifest[
        manifest["subject_id"].isin(
            test_subjects
        )
    ].copy()

    print()
    print(
        "Train subjects      :",
        len(train_subjects)
    )

    print(
        "Validation subjects :",
        len(validation_subjects)
    )

    print(
        "Test subjects       :",
        len(test_subjects)
    )

    print(
        "Train LungBeats     :",
        len(train_df)
    )

    print(
        "Validation LungBeats:",
        len(val_df)
    )

    print(
        "Test LungBeats      :",
        len(test_df)
    )

    if len(validation_subjects) == 0 or len(val_df) == 0:
        raise RuntimeError(
            f"Fold {fold}: validation split is empty."
        )

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    train_dataset = BRACETSLogMelDataset(
        train_df
    )

    val_dataset = BRACETSLogMelDataset(
        val_df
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

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    counts = (
        train_df["diagnosis"]
        .value_counts()
    )

    healthy_count = counts.get(
        "Healthy",
        0
    )

    ild_count = counts.get(
        "ILD",
        0
    )

    total_count = (
        healthy_count +
        ild_count
    )

    healthy_weight = (
        total_count /
        (2 * healthy_count)
    )

    ild_weight = (
        total_count /
        (2 * ild_count)
    )

    class_weights = torch.tensor(
        [
            healthy_weight,
            ild_weight
        ],
        dtype=torch.float32
    ).to(DEVICE)

    print()
    print(
        "Class weights:",
        class_weights.cpu().numpy()
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = CNNAttention().to(
        DEVICE
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # --------------------------------------------------------
    # OUTPUT PATHS
    # --------------------------------------------------------

    model_path = os.path.join(
        MODEL_ROOT,
        f"fold_{fold}_best.pth"
    )

    history_path = os.path.join(
        RESULT_ROOT,
        f"fold_{fold}_training_history.csv"
    )

    # --------------------------------------------------------
    # TRAINING VARIABLES
    # --------------------------------------------------------

    history = []

    best_val_accuracy = -np.inf

    best_epoch = 0

    epochs_without_improvement = 0

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        epoch_start = time.time()

        # ====================================================
        # TRAIN
        # ====================================================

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
                loss.item() *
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

        # ====================================================
        # VALIDATION
        # ====================================================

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
                    loss.item() *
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

        # ====================================================
        # HISTORY
        # ====================================================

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

            "val_f1":
                val_f1,

            "val_MCC":
                val_mcc,

            "val_Cohen_Kappa":
                val_kappa,

            "epoch_time_sec":
                epoch_time
        })

        # ====================================================
        # PRINT
        # ====================================================

        print(
            f"Fold {fold} | "
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train Loss {train_loss:.4f} | "
            f"Val Loss {val_loss:.4f} | "
            f"Train Acc {train_accuracy * 100:.2f}% | "
            f"Val Acc {val_accuracy * 100:.2f}% | "
            f"Time {epoch_time:.1f}s"
        )

        # ====================================================
        # SAVE BEST MODEL
        # ====================================================

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = (
                val_accuracy
            )

            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                {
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

                    "val_f1":
                        val_f1,

                    "val_MCC":
                        val_mcc,

                    "class_names":
                        CLASS_NAMES
                },
                model_path
            )

            print(
                "  ✓ Best model saved"
            )

        else:

            epochs_without_improvement += 1

        # ====================================================
        # EARLY STOPPING
        # ====================================================

        if (
            epochs_without_improvement
            >= PATIENCE
        ):

            print(
                "Early stopping."
            )

            break

    # --------------------------------------------------------
    # SAVE HISTORY
    # --------------------------------------------------------

    history_df = pd.DataFrame(
        history
    )

    history_df.to_csv(
        history_path,
        index=False
    )

    # --------------------------------------------------------
    # FOLD SUMMARY
    # --------------------------------------------------------

    summary.append({

        "fold":
            fold,

        "train_subjects":
            len(train_subjects),

        "validation_subjects":
            len(validation_subjects),

        "test_subjects":
            len(test_subjects),

        "train_lungbeats":
            len(train_df),

        "validation_lungbeats":
            len(val_df),

        "test_lungbeats":
            len(test_df),

        "best_epoch":
            best_epoch,

        "best_validation_accuracy":
            best_val_accuracy
    })

    print()
    print(
        f"Fold {fold} completed."
    )

    print(
        f"Best validation accuracy: "
        f"{best_val_accuracy * 100:.2f}%"
    )

    print(
        f"Best epoch: {best_epoch}"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    summary
)

summary_path = os.path.join(
    RESULT_ROOT,
    "cnn_attention_training_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

print()
print("=" * 80)
print("BRACETS CNN-ATTENTION — TRAINING COMPLETED")
print("=" * 80)

print()
print(
    summary_df.to_string(
        index=False
    )
)

print()
print("Models saved to:")
print(MODEL_ROOT)

print()
print("Results saved to:")
print(RESULT_ROOT)

print()
print("=" * 80)