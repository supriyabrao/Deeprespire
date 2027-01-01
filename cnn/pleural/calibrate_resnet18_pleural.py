import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18
from sklearn.metrics import log_loss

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

VALID_CSV = os.path.join(
    DATASET_ROOT,
    "validation_logmel_manifest.csv"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "pleural",
    "resnet18",
    "best_resnet18_pleural.pth"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "models",
    "pleural",
    "resnet18"
)

CAL_JSON = os.path.join(
    OUTPUT_DIR,
    "temperature_calibration.json"
)

PRED_CSV = os.path.join(
    OUTPUT_DIR,
    "validation_calibration_predictions.csv"
)

CLASS_NAMES = [
    "Normal",
    "Pleural_abnormality"
]

CLASS_TO_INDEX = {
    "Normal": 0,
    "Pleural_abnormality": 1
}

BATCH_SIZE = 32

DEVICE = torch.device("cpu")


print()
print("=" * 70)
print("PLEURAL RESNET18 - PROBABILITY CALIBRATION")
print("=" * 70)


# ------------------------------------------------------------
# Verify files
# ------------------------------------------------------------

for path, name in [
    (VALID_CSV, "Validation manifest"),
    (FEATURE_ROOT, "Feature directory"),
    (MODEL_PATH, "Model checkpoint")
]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{name} not found:\n{path}"
        )

print()
print("Validation manifest :", VALID_CSV)
print("Feature root        :", FEATURE_ROOT)
print("Model               :", MODEL_PATH)


# ------------------------------------------------------------
# Validation dataset
# ------------------------------------------------------------

class PleuralValidationDataset(Dataset):

    def __init__(self, csv_path, feature_root):

        self.df = pd.read_csv(csv_path)
        self.feature_root = feature_root

        if "target" not in self.df.columns:
            raise ValueError(
                "Validation manifest does not contain 'target'."
            )

        if "feature_path" not in self.df.columns:
            raise ValueError(
                "Validation manifest does not contain 'feature_path'."
            )

        if "split" in self.df.columns:

            invalid = self.df[
                self.df["split"].astype(str)
                != "validation"
            ]

            if len(invalid) > 0:
                raise ValueError(
                    "Validation manifest contains rows "
                    "with split != validation."
                )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        feature_path = os.path.join(
            self.feature_root,
            str(row["feature_path"])
        )

        if not os.path.exists(feature_path):
            raise FileNotFoundError(
                f"Feature not found:\n{feature_path}"
            )

        feature = np.load(feature_path)

        if feature.shape != (128, 63):
            raise ValueError(
                f"Unexpected feature shape {feature.shape}\n"
                f"Expected (128, 63)\n"
                f"{feature_path}"
            )

        feature = feature.astype(
            np.float32
        )

        # Exact Pleural training preprocessing:
        # replicate 1-channel Log-Mel feature across RGB channels.
        feature = np.stack(
            [
                feature,
                feature,
                feature
            ],
            axis=0
        )

        label_name = str(
            row["target"]
        )

        if label_name not in CLASS_TO_INDEX:
            raise ValueError(
                f"Unknown label: {label_name}"
            )

        label = CLASS_TO_INDEX[
            label_name
        ]

        return (
            torch.tensor(
                feature,
                dtype=torch.float32
            ),
            torch.tensor(
                label,
                dtype=torch.long
            ),
            label_name,
            str(row["feature_path"])
        )


# ------------------------------------------------------------
# Load validation data
# ------------------------------------------------------------

dataset = PleuralValidationDataset(
    VALID_CSV,
    FEATURE_ROOT
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print()
print("Validation samples :", len(dataset))

print()
print("Validation distribution:")
print(
    dataset.df["target"].value_counts()
)


# ------------------------------------------------------------
# Build exact model
# ------------------------------------------------------------

print()
print("Loading Pleural ResNet18...")


def build_model():

    model = resnet18(
        weights=None
    )

    model.fc = nn.Sequential(
        nn.Dropout(
            p=0.4
        ),
        nn.Linear(
            model.fc.in_features,
            2
        )
    )

    return model


model = build_model()

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

if not isinstance(checkpoint, dict):
    raise ValueError(
        "Unexpected checkpoint format."
    )

if "model_state_dict" not in checkpoint:
    raise ValueError(
        "Checkpoint does not contain model_state_dict."
    )

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully.")

if "epoch" in checkpoint:
    print(
        "Checkpoint epoch :",
        checkpoint["epoch"]
    )

if "best_val_accuracy" in checkpoint:
    print(
        "Stored best validation accuracy :",
        f"{checkpoint['best_val_accuracy'] * 100:.4f}%"
    )


# ------------------------------------------------------------
# Generate validation logits
# ------------------------------------------------------------

print()
print("Generating validation predictions...")

all_logits = []
all_targets = []
all_labels = []
all_paths = []

with torch.no_grad():

    for features, labels, label_names, paths in loader:

        features = features.to(
            DEVICE
        )

        logits = model(
            features
        )

        all_logits.append(
            logits.cpu()
        )

        all_targets.append(
            labels.cpu()
        )

        all_labels.extend(
            list(label_names)
        )

        all_paths.extend(
            list(paths)
        )

logits = torch.cat(
    all_logits,
    dim=0
)

targets = torch.cat(
    all_targets,
    dim=0
)

y_true = targets.numpy()

raw_probs = torch.softmax(
    logits,
    dim=1
).numpy()

raw_predictions = np.argmax(
    raw_probs,
    axis=1
)


# ------------------------------------------------------------
# ECE
# ------------------------------------------------------------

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

    total = 0.0

    edges = np.linspace(
        0.0,
        1.0,
        bins + 1
    )

    for i in range(bins):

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

        total += (
            fraction
            *
            abs(
                bin_accuracy
                -
                bin_confidence
            )
        )

    return float(total)


# ------------------------------------------------------------
# Binary Brier score
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Raw metrics
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Temperature scaling
# ------------------------------------------------------------

print()
print("Optimizing temperature...")

logits_device = logits.to(
    DEVICE
)

targets_device = targets.to(
    DEVICE
)

temperature = nn.Parameter(
    torch.tensor(
        [1.0],
        dtype=torch.float32,
        device=DEVICE
    )
)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.LBFGS(
    [temperature],
    lr=0.01,
    max_iter=100,
    tolerance_grad=1e-7,
    tolerance_change=1e-9
)


def closure():

    optimizer.zero_grad()

    T = torch.clamp(
        temperature,
        min=0.05,
        max=20.0
    )

    loss = criterion(
        logits_device / T,
        targets_device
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
    .cpu()
    .item()
)


# ------------------------------------------------------------
# Calibrated probabilities
# ------------------------------------------------------------

calibrated_probs = torch.softmax(
    logits_device / T,
    dim=1
).detach().cpu().numpy()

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


# ------------------------------------------------------------
# Save validation predictions
# ------------------------------------------------------------

output_df = pd.DataFrame(
    {
        "feature_path":
            all_paths,

        "true_label":
            all_labels,

        "raw_predicted_label": [
            CLASS_NAMES[i]
            for i in raw_predictions
        ],

        "raw_Normal":
            raw_probs[:, 0],

        "raw_Pleural_abnormality":
            raw_probs[:, 1],

        "calibrated_predicted_label": [
            CLASS_NAMES[i]
            for i in calibrated_predictions
        ],

        "calibrated_Normal":
            calibrated_probs[:, 0],

        "calibrated_Pleural_abnormality":
            calibrated_probs[:, 1]
    }
)

output_df.to_csv(
    PRED_CSV,
    index=False
)


# ------------------------------------------------------------
# Save calibration
# ------------------------------------------------------------

calibration = {

    "model":
        "Pleural ResNet18",

    "model_path":
        MODEL_PATH,

    "validation_csv":
        VALID_CSV,

    "classes":
        CLASS_NAMES,

    "validation_samples":
        int(len(y_true)),

    "temperature":
        T,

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


# ------------------------------------------------------------
# Final output
# ------------------------------------------------------------

print()
print("=" * 70)
print("PLEURAL CALIBRATION COMPLETE")
print("=" * 70)

print()
print(
    "Validation samples :",
    len(y_true)
)

print(
    "Temperature        :",
    f"{T:.6f}"
)

print()
print("RAW")
print(
    f"Accuracy   : {raw_accuracy:.6f}"
)
print(
    f"NLL        : {raw_nll:.6f}"
)
print(
    f"Brier      : {raw_brier:.6f}"
)
print(
    f"ECE        : {raw_ece:.6f}"
)

print()
print("CALIBRATED")
print(
    f"Accuracy   : {cal_accuracy:.6f}"
)
print(
    f"NLL        : {cal_nll:.6f}"
)
print(
    f"Brier      : {cal_brier:.6f}"
)
print(
    f"ECE        : {cal_ece:.6f}"
)

print()
print("Calibration file:")
print(CAL_JSON)

print()
print("Validation predictions:")
print(PRED_CSV)

print()
print("=" * 70)

