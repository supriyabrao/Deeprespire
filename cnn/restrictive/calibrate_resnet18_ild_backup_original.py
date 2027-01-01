import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss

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
    "Restrictive_ILD"
)

CAL_JSON = os.path.join(
    MODEL_ROOT,
    "temperature_calibration.json"
)

PRED_CSV = os.path.join(
    MODEL_ROOT,
    "validation_calibration_predictions.csv"
)

SEED = 42

CLASS_NAMES = [
    "Healthy",
    "ILD"
]

LABEL_MAP = {
    "Healthy": 0,
    "ILD": 1
}

DEVICE = torch.device("cpu")


print()
print("=" * 80)
print("RESTRICTIVE / ILD RESNET18 - ENSEMBLE CALIBRATION")
print("=" * 80)

print()
print("Manifest :", MANIFEST_PATH)
print("Folds    :", FOLDS_PATH)
print("Models   :", MODEL_ROOT)


# ============================================================
# FILE CHECKS
# ============================================================

for path in [
    MANIFEST_PATH,
    FOLDS_PATH
]:

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

for fold in range(1, 6):

    model_path = os.path.join(
        MODEL_ROOT,
        f"fold_{fold}_best.pth"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Missing fold checkpoint:\n{model_path}"
        )


# ============================================================
# LOAD MASTER DATA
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

print()
print("Total LungBeats :", len(manifest))
print(
    "Subjects        :",
    manifest["subject_id"].nunique()
)

print()
print("Diagnosis:")
print(
    manifest["diagnosis"].value_counts()
)


# ============================================================
# DATASET
# ============================================================

class BRACETSLogMelDataset(Dataset):

    def __init__(
        self,
        dataframe
    ):

        self.df = dataframe.reset_index(
            drop=True
        )

    def __len__(self):

        return len(self.df)

    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[index]

        feature_path = str(
            row["feature_path"]
        )

        if os.path.isabs(feature_path):

            full_path = feature_path

        else:

            full_path = os.path.join(
                DATASET_ROOT,
                feature_path
            )

        if not os.path.exists(full_path):

            raise FileNotFoundError(
                f"Feature not found:\n{full_path}"
            )

        feature = np.load(
            full_path
        )

        feature = np.asarray(
            feature,
            dtype=np.float32
        )

        if feature.shape != (
            64,
            126
        ):

            raise ValueError(
                f"Unexpected feature shape "
                f"{feature.shape}\n"
                f"Expected (64, 126)\n"
                f"{full_path}"
            )

        # Training uses one-channel features.
        feature = np.expand_dims(
            feature,
            axis=0
        )

        label = LABEL_MAP[
            str(row["diagnosis"])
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
# EXACT CUSTOM RESNET18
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
            or
            in_channels != out_channels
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

        identity = self.shortcut(
            x
        )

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

        out += identity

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

        self.in_channels = out_channels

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
# RECONSTRUCT EACH FOLD'S SUBJECT-LEVEL VALIDATION SET
# ============================================================

all_records = []

for fold in range(1, 6):

    print()
    print("-" * 80)
    print(
        f"Processing fold {fold}"
    )
    print("-" * 80)

    fold_column = (
        f"Fold{fold}"
    )

    if fold_column not in folds.columns:

        raise ValueError(
            f"Missing {fold_column} in subject folds file."
        )

    official_train_subjects = (
        folds[
            folds[fold_column] == "Train"
        ]["SubjectID"]
        .astype(str)
        .str.zfill(2)
        .tolist()
    )

    test_subjects = (
        folds[
            folds[fold_column] == "Test"
        ]["SubjectID"]
        .astype(str)
        .str.zfill(2)
        .tolist()
    )

    training_pool = manifest[
        manifest["subject_id"].isin(
            official_train_subjects
        )
    ].copy()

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
        .reset_index(
            drop=True
        )
    )

    subject_labels = (
        subject_table["diagnosis"]
        .map(LABEL_MAP)
        .values
    )

    train_subjects, validation_subjects = (
        train_test_split(
            subject_table["subject_id"].values,
            test_size=0.20,
            random_state=SEED,
            stratify=subject_labels
        )
    )

    validation_subjects = set(
        validation_subjects
    )

    validation_df = training_pool[
        training_pool["subject_id"].isin(
            validation_subjects
        )
    ].copy()

    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if (
        validation_df["subject_id"]
        .nunique()
        != len(validation_subjects)
    ):

        raise RuntimeError(
            f"Fold {fold}: validation subject reconstruction failed."
        )

    print(
        "Validation subjects :",
        len(validation_subjects)
    )

    print(
        "Validation LungBeats:",
        len(validation_df)
    )

    print(
        "Validation labels:"
    )

    print(
        validation_df["diagnosis"].value_counts()
    )

    dataset = BRACETSLogMelDataset(
        validation_df
    )

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0
    )

    model_path = os.path.join(
        MODEL_ROOT,
        f"fold_{fold}_best.pth"
    )

    model = ResNet18(
        num_classes=2
    ).to(
        DEVICE
    )

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE
    )

    if (
        isinstance(checkpoint, dict)
        and
        "model_state_dict" in checkpoint
    ):

        state_dict = checkpoint[
            "model_state_dict"
        ]

    else:

        state_dict = checkpoint

    cleaned_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith(
            "module."
        ):

            key = key[7:]

        cleaned_state_dict[key] = value

    model.load_state_dict(
        cleaned_state_dict,
        strict=True
    )

    model.eval()

    with torch.no_grad():

        for features, labels in loader:

            logits = model(
                features.to(DEVICE)
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            ).cpu().numpy()

            for i in range(
                len(labels)
            ):

                row = validation_df.iloc[
                    len(all_records) % len(validation_df)
                ]

            # handled below through a separate indexed pass

    # --------------------------------------------------------
    # Re-run with explicit dataframe indexing
    # --------------------------------------------------------

    local_logits = []
    local_labels = []
    local_paths = []

    with torch.no_grad():

        for batch_index, (
            features,
            labels
        ) in enumerate(loader):

            logits = model(
                features.to(DEVICE)
            )

            local_logits.extend(
                logits.cpu().numpy()
            )

            local_labels.extend(
                labels.cpu().numpy()
            )

    local_logits = np.asarray(
        local_logits
    )

    local_labels = np.asarray(
        local_labels
    )

    local_probs = (
        torch.softmax(
            torch.tensor(
                local_logits,
                dtype=torch.float32
            ),
            dim=1
        )
        .numpy()
    )

    validation_df = validation_df.reset_index(
        drop=True
    )

    for i in range(
        len(validation_df)
    ):

        all_records.append(
            {
                "fold":
                    fold,

                "feature_path":
                    str(
                        validation_df.iloc[i][
                            "feature_path"
                        ]
                    ),

                "subject_id":
                    str(
                        validation_df.iloc[i][
                            "subject_id"
                        ]
                    ),

                "true_label":
                    str(
                        validation_df.iloc[i][
                            "diagnosis"
                        ]
                    ),

                "true_index":
                    int(
                        local_labels[i]
                    ),

                "logit_healthy":
                    float(
                        local_logits[i, 0]
                    ),

                "logit_ild":
                    float(
                        local_logits[i, 1]
                    ),

                "prob_healthy":
                    float(
                        local_probs[i, 0]
                    ),

                "prob_ild":
                    float(
                        local_probs[i, 1]
                    )
            }
        )


# ============================================================
# CONVERT TO DATAFRAME
# ============================================================

pred_df = pd.DataFrame(
    all_records
)

print()
print("=" * 80)
print("VALIDATION PREDICTIONS COLLECTED")
print("=" * 80)

print()
print(
    "Total validation predictions:",
    len(pred_df)
)

print(
    "Unique subjects:",
    pred_df["subject_id"].nunique()
)


# ============================================================
# AGGREGATE FIVE-FOLD VALIDATION PREDICTIONS
# ============================================================

# Each fold contributes predictions for its own
# subject-level validation split.

aggregate = (
    pred_df
    .groupby(
        [
            "subject_id",
            "true_index",
            "true_label"
        ],
        as_index=False
    )
    .agg(
        {
            "prob_healthy": "mean",
            "prob_ild": "mean"
        }
    )
)

y_true = aggregate[
    "true_index"
].to_numpy(
    dtype=int
)

raw_probs = aggregate[
    [
        "prob_healthy",
        "prob_ild"
    ]
].to_numpy(
    dtype=float
)

raw_predictions = np.argmax(
    raw_probs,
    axis=1
)


# ============================================================
# ECE
# ============================================================

def calculate_ece(
    probabilities,
    targets,
    bins=10
):

    confidence = np.max(
        probabilities,
        axis=1
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    correct = (
        predictions == targets
    )

    edges = np.linspace(
        0.0,
        1.0,
        bins + 1
    )

    ece = 0.0

    for i in range(
        bins
    ):

        low = edges[i]
        high = edges[i + 1]

        if i == bins - 1:

            mask = (
                (confidence >= low)
                &
                (confidence <= high)
            )

        else:

            mask = (
                (confidence >= low)
                &
                (confidence < high)
            )

        if not np.any(mask):
            continue

        bin_accuracy = np.mean(
            correct[mask]
        )

        bin_confidence = np.mean(
            confidence[mask]
        )

        fraction = (
            np.sum(mask)
            /
            len(targets)
        )

        ece += (
            fraction
            *
            abs(
                bin_accuracy
                -
                bin_confidence
            )
        )

    return float(ece)


def brier_score(
    probabilities,
    targets
):

    one_hot = np.eye(2)[
        targets
    ]

    return float(
        np.mean(
            np.sum(
                (
                    probabilities
                    -
                    one_hot
                ) ** 2,
                axis=1
            )
        )
    )


# ============================================================
# RAW METRICS
# ============================================================

raw_accuracy = float(
    np.mean(
        raw_predictions == y_true
    )
)

raw_nll = float(
    log_loss(
        y_true,
        raw_probs,
        labels=[0, 1]
    )
)

raw_brier = brier_score(
    raw_probs,
    y_true
)

raw_ece = calculate_ece(
    raw_probs,
    y_true
)


# ============================================================
# TEMPERATURE SCALING ON AGGREGATED LOG-PROBABILITIES
# ============================================================

# Deployment averages fold probabilities.
# Therefore we calibrate the same aggregated probability
# representation used by the final ensemble.

epsilon = 1e-12

log_probability_matrix = np.log(
    np.clip(
        raw_probs,
        epsilon,
        1.0
    )
)

log_probability_tensor = torch.tensor(
    log_probability_matrix,
    dtype=torch.float32
)

target_tensor = torch.tensor(
    y_true,
    dtype=torch.long
)

temperature = nn.Parameter(
    torch.tensor(
        [1.0],
        dtype=torch.float32
    )
)

optimizer = torch.optim.LBFGS(
    [temperature],
    lr=0.01,
    max_iter=100,
    tolerance_grad=1e-7,
    tolerance_change=1e-9
)

criterion = nn.CrossEntropyLoss()


def closure():

    optimizer.zero_grad()

    T = torch.clamp(
        temperature,
        min=0.05,
        max=20.0
    )

    scaled_logits = (
        log_probability_tensor
        /
        T
    )

    loss = criterion(
        scaled_logits,
        target_tensor
    )

    loss.backward()

    return loss


optimizer.step(
    closure
)

T = float(
    torch.clamp(
        temperature,
        min=0.05,
        max=20.0
    )
    .detach()
    .item()
)


# ============================================================
# CALIBRATED PROBABILITIES
# ============================================================

calibrated_probs_tensor = torch.softmax(
    log_probability_tensor / T,
    dim=1
)

calibrated_probs = (
    calibrated_probs_tensor
    .detach()
    .numpy()
)

calibrated_predictions = np.argmax(
    calibrated_probs,
    axis=1
)

cal_accuracy = float(
    np.mean(
        calibrated_predictions == y_true
    )
)

cal_nll = float(
    log_loss(
        y_true,
        calibrated_probs,
        labels=[0, 1]
    )
)

cal_brier = brier_score(
    calibrated_probs,
    y_true
)

cal_ece = calculate_ece(
    calibrated_probs,
    y_true
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

aggregate["raw_healthy"] = (
    raw_probs[:, 0]
)

aggregate["raw_ild"] = (
    raw_probs[:, 1]
)

aggregate["raw_prediction"] = [
    CLASS_NAMES[i]
    for i in raw_predictions
]

aggregate["calibrated_healthy"] = (
    calibrated_probs[:, 0]
)

aggregate["calibrated_ild"] = (
    calibrated_probs[:, 1]
)

aggregate["calibrated_prediction"] = [
    CLASS_NAMES[i]
    for i in calibrated_predictions
]

aggregate.to_csv(
    PRED_CSV,
    index=False
)


# ============================================================
# SAVE CALIBRATION
# ============================================================

calibration = {

    "model":
        "Restrictive / ILD Custom ResNet18 5-Fold Ensemble",

    "model_directory":
        MODEL_ROOT,

    "manifest":
        MANIFEST_PATH,

    "subject_folds":
        FOLDS_PATH,

    "classes":
        CLASS_NAMES,

    "validation_subjects":
        int(
            aggregate["subject_id"]
            .nunique()
        ),

    "validation_samples":
        int(
            len(aggregate)
        ),

    "temperature":
        T,

    "calibration_method":
        "Temperature Scaling",

    "aggregation":
        "Mean five-fold probability",

    "raw": {
        "accuracy":
            raw_accuracy,
        "nll":
            raw_nll,
        "brier":
            raw_brier,
        "ece":
            raw_ece
    },

    "calibrated": {
        "accuracy":
            cal_accuracy,
        "nll":
            cal_nll,
        "brier":
            cal_brier,
        "ece":
            cal_ece
    }
}

os.makedirs(
    MODEL_ROOT,
    exist_ok=True
)

with open(
    CAL_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        calibration,
        f,
        indent=4
    )


# ============================================================
# FINAL REPORT
# ============================================================

print()
print("=" * 80)
print("ILD CALIBRATION COMPLETE")
print("=" * 80)

print()
print(
    "Validation subjects :",
    aggregate["subject_id"].nunique()
)

print(
    "Validation samples  :",
    len(aggregate)
)

print(
    "Temperature         :",
    f"{T:.6f}"
)

print()
print("RAW")
print(
    f"Accuracy : {raw_accuracy:.6f}"
)
print(
    f"NLL      : {raw_nll:.6f}"
)
print(
    f"Brier    : {raw_brier:.6f}"
)
print(
    f"ECE      : {raw_ece:.6f}"
)

print()
print("CALIBRATED")
print(
    f"Accuracy : {cal_accuracy:.6f}"
)
print(
    f"NLL      : {cal_nll:.6f}"
)
print(
    f"Brier    : {cal_brier:.6f}"
)
print(
    f"ECE      : {cal_ece:.6f}"
)

print()
print("Calibration file:")
print(CAL_JSON)

print()
print("Validation predictions:")
print(PRED_CSV)

print()
print("=" * 80)

