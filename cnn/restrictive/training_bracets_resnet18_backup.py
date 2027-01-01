import os
import time
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# BRACETS ILD — RESNET18
# ============================================================

PROJECT_ROOT = (
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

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

MODEL_ROOT = os.path.join(
    PROJECT_ROOT,
    "models",
    "restrictive",
    "BRACETS_ILD",
    "ResNet18"
)

RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "results",
    "Restrictive",
    "BRACETS_ILD",
    "ResNet18"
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
# CONFIGURATION
# ============================================================

SEED = 42

BATCH_SIZE = 64

NUM_EPOCHS = 50

LEARNING_RATE = 0.001

WEIGHT_DECAY = 1e-4

PATIENCE = 10

NUM_CLASSES = 2

INPUT_HEIGHT = 64

INPUT_WIDTH = 126


LABEL_MAP = {
    "Healthy": 0,
    "ILD": 1
}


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
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# PRINT HEADER
# ============================================================

print()
print("=" * 80)
print("BRACETS ILD — RESNET18")
print("=" * 80)

print()
print("Device       :", device)

print(
    "Dataset Root:",
    DATASET_ROOT
)

print(
    "Manifest     :",
    MANIFEST_PATH
)

print(
    "Folds        :",
    FOLDS_PATH
)


# ============================================================
# DATASET
# ============================================================

class BRACETSLogMelDataset(Dataset):

    def __init__(
        self,
        dataframe
    ):

        self.df = (
            dataframe
            .reset_index(drop=True)
            .copy()
        )


    def __len__(self):

        return len(
            self.df
        )


    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[index]

        feature_path = (
            row["feature_path"]
        )

        feature = np.load(
            feature_path
        )


        if feature.shape != (
            INPUT_HEIGHT,
            INPUT_WIDTH
        ):

            raise ValueError(
                f"Unexpected feature shape "
                f"{feature.shape}\n"
                f"File: {feature_path}"
            )


        feature = (
            feature
            .astype(np.float32)
        )


        # 64 × 126
        #     ↓
        # 1 × 64 × 126

        feature = np.expand_dims(
            feature,
            axis=0
        )


        label = LABEL_MAP[
            row["diagnosis"]
        ]


        return (
            torch.tensor(
                feature,
                dtype=torch.float32
            ),

            torch.tensor(
                label,
                dtype=torch.long
            )
        )


# ============================================================
# RESNET18
# ============================================================

class BasicBlock(nn.Module):

    expansion = 1


    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1
    ):

        super().__init__()


        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )


        self.bn1 = nn.BatchNorm2d(
            out_channels
        )


        self.relu = nn.ReLU(
            inplace=True
        )


        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )


        self.bn2 = nn.BatchNorm2d(
            out_channels
        )


        if (
            stride != 1
            or in_channels != out_channels
        ):

            self.shortcut = nn.Sequential(

                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),

                nn.BatchNorm2d(
                    out_channels
                )
            )

        else:

            self.shortcut = nn.Identity()


    def forward(
        self,
        x
    ):

        identity = x


        out = self.conv1(
            x
        )

        out = self.bn1(
            out
        )

        out = self.relu(
            out
        )


        out = self.conv2(
            out
        )

        out = self.bn2(
            out
        )


        out = out + self.shortcut(
            identity
        )

        out = self.relu(
            out
        )


        return out


class ResNet18(nn.Module):

    def __init__(
        self,
        num_classes=2
    ):

        super().__init__()


        self.in_channels = 64


        # ----------------------------------------------------
        # Initial convolution
        # ----------------------------------------------------

        self.conv1 = nn.Conv2d(
            1,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )


        self.bn1 = nn.BatchNorm2d(
            64
        )


        self.relu = nn.ReLU(
            inplace=True
        )


        self.maxpool = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1
        )


        # ----------------------------------------------------
        # ResNet18 blocks
        # ----------------------------------------------------

        self.layer1 = self._make_layer(
            64,
            2,
            stride=1
        )


        self.layer2 = self._make_layer(
            128,
            2,
            stride=2
        )


        self.layer3 = self._make_layer(
            256,
            2,
            stride=2
        )


        self.layer4 = self._make_layer(
            512,
            2,
            stride=2
        )


        self.avgpool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )


        self.fc = nn.Linear(
            512,
            num_classes
        )


        self._initialize_weights()


    def _make_layer(
        self,
        out_channels,
        blocks,
        stride
    ):

        layers = []


        layers.append(
            BasicBlock(
                self.in_channels,
                out_channels,
                stride
            )
        )


        self.in_channels = (
            out_channels
        )


        for _ in range(
            1,
            blocks
        ):

            layers.append(
                BasicBlock(
                    self.in_channels,
                    out_channels
                )
            )


        return nn.Sequential(
            *layers
        )


    def _initialize_weights(
        self
    ):

        for module in self.modules():

            if isinstance(
                module,
                nn.Conv2d
            ):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )


            elif isinstance(
                module,
                nn.BatchNorm2d
            ):

                nn.init.constant_(
                    module.weight,
                    1
                )

                nn.init.constant_(
                    module.bias,
                    0
                )


            elif isinstance(
                module,
                nn.Linear
            ):

                nn.init.normal_(
                    module.weight,
                    0,
                    0.01
                )

                nn.init.constant_(
                    module.bias,
                    0
                )


    def forward(
        self,
        x
    ):

        x = self.conv1(
            x
        )

        x = self.bn1(
            x
        )

        x = self.relu(
            x
        )

        x = self.maxpool(
            x
        )


        x = self.layer1(
            x
        )

        x = self.layer2(
            x
        )

        x = self.layer3(
            x
        )

        x = self.layer4(
            x
        )


        x = self.avgpool(
            x
        )


        x = torch.flatten(
            x,
            1
        )


        x = self.fc(
            x
        )


        return x


# ============================================================
# LOAD DATA
# ============================================================

manifest = pd.read_csv(
    MANIFEST_PATH
)

folds = pd.read_csv(
    FOLDS_PATH
)


manifest["subject_id"] = (
    manifest[
        "subject_id"
    ]
    .astype(str)
    .str.zfill(2)
)


folds["SubjectID"] = (
    folds[
        "SubjectID"
    ]
    .astype(str)
    .str.zfill(2)
)


print()
print("=" * 80)
print("DATASET")
print("=" * 80)

print(
    "Total LungBeats:",
    len(manifest)
)

print(
    "Subjects:",
    manifest[
        "subject_id"
    ].nunique()
)

print(
    "\nDiagnosis:"
)

print(
    manifest[
        "diagnosis"
    ].value_counts()
)


# ============================================================
# FIVE-FOLD TRAINING
# ============================================================

all_fold_results = []


for fold in range(
    1,
    6
):

    print()
    print("=" * 80)
    print(
        f"BRACETS RESNET18 — FOLD {fold}"
    )
    print("=" * 80)


    fold_column = (
        f"Fold{fold}"
    )


    # --------------------------------------------------------
    # OFFICIAL TEST SUBJECTS
    # --------------------------------------------------------

    official_train_subjects = (
        folds[
            folds[
                fold_column
            ] == "Train"
        ][
            "SubjectID"
        ].tolist()
    )


    test_subjects = (
        folds[
            folds[
                fold_column
            ] == "Test"
        ][
            "SubjectID"
        ].tolist()
    )


    # --------------------------------------------------------
    # TRAINING POOL
    # --------------------------------------------------------

    training_pool = manifest[
        manifest[
            "subject_id"
        ].isin(
            official_train_subjects
        )
    ].copy()


    test_df = manifest[
        manifest[
            "subject_id"
        ].isin(
            test_subjects
        )
    ].copy()


    # --------------------------------------------------------
    # SUBJECT-LEVEL VALIDATION SPLIT
    # --------------------------------------------------------

    subject_table = (
        training_pool[
            [
                "subject_id",
                "diagnosis"
            ]
        ]
        .drop_duplicates(
            "subject_id"
        )
    )


    subject_labels = (
        subject_table[
            "diagnosis"
        ]
        .map(
            LABEL_MAP
        )
        .values
    )


    train_subjects, validation_subjects = (
        train_test_split(
            subject_table[
                "subject_id"
            ].values,

            test_size=0.20,

            random_state=SEED,

            stratify=subject_labels
        )
    )


    train_subjects = set(
        train_subjects
    )

    validation_subjects = set(
        validation_subjects
    )


    train_df = training_pool[
        training_pool[
            "subject_id"
        ].isin(
            train_subjects
        )
    ].copy()


    validation_df = training_pool[
        training_pool[
            "subject_id"
        ].isin(
            validation_subjects
        )
    ].copy()


    # --------------------------------------------------------
    # SAFETY CHECK
    # --------------------------------------------------------

    train_set = set(
        train_df[
            "subject_id"
        ]
    )

    validation_set = set(
        validation_df[
            "subject_id"
        ]
    )

    test_set = set(
        test_df[
            "subject_id"
        ]
    )


    assert (
        train_set.isdisjoint(
            validation_set
        )
    )

    assert (
        train_set.isdisjoint(
            test_set
        )
    )

    assert (
        validation_set.isdisjoint(
            test_set
        )
    )


    print()
    print(
        "Train subjects      :",
        len(train_set)
    )

    print(
        "Validation subjects :",
        len(validation_set)
    )

    print(
        "Test subjects       :",
        len(test_set)
    )


    print(
        "Train LungBeats     :",
        len(train_df)
    )

    print(
        "Validation LungBeats:",
        len(validation_df)
    )

    print(
        "Test LungBeats      :",
        len(test_df)
    )


    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    train_dataset = (
        BRACETSLogMelDataset(
            train_df
        )
    )


    validation_dataset = (
        BRACETSLogMelDataset(
            validation_df
        )
    )


    # --------------------------------------------------------
    # DATALOADERS
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        )
    )


    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        )
    )


    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    train_labels = (
        train_df[
            "diagnosis"
        ]
        .map(
            LABEL_MAP
        )
        .values
    )


    class_weights = (
        compute_class_weight(
            class_weight="balanced",

            classes=np.array(
                [0, 1]
            ),

            y=train_labels
        )
    )


    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    ).to(
        device
    )


    print()
    print(
        "Class weights:",
        class_weights.cpu().numpy()
    )


    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = ResNet18(
        num_classes=NUM_CLASSES
    ).to(
        device
    )


    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )


    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )


    # --------------------------------------------------------
    # SCHEDULER
    # --------------------------------------------------------

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=4
        )
    )


    # --------------------------------------------------------
    # TRACKING
    # --------------------------------------------------------

    best_validation_accuracy = (
        -np.inf
    )

    best_epoch = 0

    patience_counter = 0

    history = []


    model_path = os.path.join(
        MODEL_ROOT,
        f"fold_{fold}_best.pth"
    )


    # ========================================================
    # TRAINING
    # ========================================================

    for epoch in range(
        NUM_EPOCHS
    ):

        start_time = (
            time.time()
        )


        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        model.train()

        running_loss = 0.0

        correct = 0

        total = 0


        for features, labels in (
            train_loader
        ):

            features = features.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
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


            running_loss += (
                loss.item()
                *
                labels.size(0)
            )


            predictions = (
                torch.argmax(
                    outputs,
                    dim=1
                )
            )


            correct += (
                predictions == labels
            ).sum().item()


            total += (
                labels.size(0)
            )


        train_loss = (
            running_loss / total
        )


        train_accuracy = (
            correct / total
        )


        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        model.eval()

        validation_loss_total = 0.0

        validation_correct = 0

        validation_total = 0


        with torch.no_grad():

            for features, labels in (
                validation_loader
            ):

                features = features.to(
                    device,
                    non_blocking=True
                )

                labels = labels.to(
                    device,
                    non_blocking=True
                )


                outputs = model(
                    features
                )


                loss = criterion(
                    outputs,
                    labels
                )


                validation_loss_total += (
                    loss.item()
                    *
                    labels.size(0)
                )


                predictions = (
                    torch.argmax(
                        outputs,
                        dim=1
                    )
                )


                validation_correct += (
                    predictions == labels
                ).sum().item()


                validation_total += (
                    labels.size(0)
                )


        validation_loss = (
            validation_loss_total
            /
            validation_total
        )


        validation_accuracy = (
            validation_correct
            /
            validation_total
        )


        scheduler.step(
            validation_accuracy
        )


        current_lr = (
            optimizer
            .param_groups[0]
            ["lr"]
        )


        epoch_time = (
            time.time()
            -
            start_time
        )


        history.append(
            {
                "fold":
                    fold,

                "epoch":
                    epoch + 1,

                "train_loss":
                    train_loss,

                "validation_loss":
                    validation_loss,

                "train_accuracy":
                    train_accuracy,

                "validation_accuracy":
                    validation_accuracy,

                "learning_rate":
                    current_lr,

                "epoch_time_sec":
                    epoch_time
            }
        )


        print(
            f"Fold {fold} | "
            f"Epoch {epoch + 1:03d}/{NUM_EPOCHS} | "
            f"Train Loss {train_loss:.4f} | "
            f"Val Loss {validation_loss:.4f} | "
            f"Train Acc "
            f"{train_accuracy * 100:.2f}% | "
            f"Val Acc "
            f"{validation_accuracy * 100:.2f}%"
        )


        # ----------------------------------------------------
        # SAVE BEST
        # ----------------------------------------------------

        if (
            validation_accuracy
            >
            best_validation_accuracy
        ):

            best_validation_accuracy = (
                validation_accuracy
            )

            best_epoch = (
                epoch + 1
            )

            patience_counter = 0


            torch.save(
                {
                    "fold":
                        fold,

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
                            "ILD"
                        ]
                },

                model_path
            )


            print(
                "  ✓ Best model saved"
            )


        else:

            patience_counter += 1


        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if (
            patience_counter
            >=
            PATIENCE
        ):

            print(
                "Early stopping."
            )

            break


    # ========================================================
    # SAVE HISTORY
    # ========================================================

    history_df = pd.DataFrame(
        history
    )


    history_path = os.path.join(
        RESULT_ROOT,
        f"fold_{fold}_training_history.csv"
    )


    history_df.to_csv(
        history_path,
        index=False
    )


    # ========================================================
    # FOLD SUMMARY
    # ========================================================

    fold_result = {

        "fold":
            fold,

        "train_subjects":
            len(train_set),

        "validation_subjects":
            len(validation_set),

        "test_subjects":
            len(test_set),

        "train_lungbeats":
            len(train_df),

        "validation_lungbeats":
            len(validation_df),

        "test_lungbeats":
            len(test_df),

        "best_epoch":
            best_epoch,

        "best_validation_accuracy":
            best_validation_accuracy
    }


    all_fold_results.append(
        fold_result
    )


    print()
    print(
        f"Fold {fold} completed."
    )

    print(
        "Best validation accuracy:",
        f"{best_validation_accuracy * 100:.2f}%"
    )

    print(
        "Best epoch:",
        best_epoch
    )


# ============================================================
# SAVE FIVE-FOLD TRAINING SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    all_fold_results
)


summary_path = os.path.join(
    RESULT_ROOT,
    "resnet18_five_fold_training_summary.csv"
)


summary_df.to_csv(
    summary_path,
    index=False
)


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 80)
print("BRACETS RESNET18 — TRAINING COMPLETED")
print("=" * 80)

print()

print(
    summary_df.to_string(
        index=False
    )
)

print()

print(
    "Models saved to:"
)

print(
    MODEL_ROOT
)

print()

print(
    "Results saved to:"
)

print(
    RESULT_ROOT
)

print()
print("=" * 80)