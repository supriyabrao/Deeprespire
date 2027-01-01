import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss

PRED_CSV = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\Neoplastic_ResNet50_Results-20260903T075844Z-1-001\Neoplastic_ResNet50_Results\resnet18_groupaware_predictions.csv"

OUT_DIR = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\models\neoplastic\groupaware_resnet18"

CAL_JSON = os.path.join(
    OUT_DIR,
    "temperature_calibration.json"
)

CAL_PRED_CSV = os.path.join(
    OUT_DIR,
    "validation_calibration_predictions.csv"
)

CLASS_NAMES = [
    "Normal",
    "Neoplastic"
]

print()
print("=" * 70)
print("NEOPLASTIC RESNET18 GROUP-AWARE - CALIBRATION")
print("=" * 70)

if not os.path.exists(PRED_CSV):
    raise FileNotFoundError(PRED_CSV)

df = pd.read_csv(PRED_CSV)

required = [
    "fold",
    "path",
    "true_label",
    "probability_neoplastic"
]

for c in required:
    if c not in df.columns:
        raise ValueError(
            f"Missing column: {c}"
        )

print()
print("Rows:", len(df))
print("Folds:", sorted(df["fold"].unique().tolist()))
print()
print("Class distribution:")
print(df["true_label"].value_counts().sort_index())

if df["path"].duplicated().any():
    raise ValueError(
        "Duplicate image paths detected."
    )

y = df["true_label"].to_numpy(
    dtype=int
)

p_neoplastic = df[
    "probability_neoplastic"
].to_numpy(
    dtype=float
)

if np.any(p_neoplastic <= 0) or np.any(p_neoplastic >= 1):
    p_neoplastic = np.clip(
        p_neoplastic,
        1e-7,
        1 - 1e-7
    )

raw_probs = np.column_stack(
    [
        1.0 - p_neoplastic,
        p_neoplastic
    ]
)

raw_pred = np.argmax(
    raw_probs,
    axis=1
)

raw_accuracy = float(
    np.mean(
        raw_pred == y
    )
)

raw_nll = float(
    log_loss(
        y,
        raw_probs,
        labels=[0, 1]
    )
)


def brier(probs, targets):

    one_hot = np.eye(2)[targets]

    return float(
        np.mean(
            np.sum(
                (probs - one_hot) ** 2,
                axis=1
            )
        )
    )


def ece(probs, targets, bins=10):

    confidence = np.max(
        probs,
        axis=1
    )

    predictions = np.argmax(
        probs,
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

    value = 0.0

    for i in range(bins):

        lo = edges[i]
        hi = edges[i + 1]

        if i == bins - 1:

            mask = (
                (confidence >= lo)
                &
                (confidence <= hi)
            )

        else:

            mask = (
                (confidence >= lo)
                &
                (confidence < hi)
            )

        if not np.any(mask):
            continue

        value += (
            np.mean(mask)
            *
            abs(
                np.mean(correct[mask])
                -
                np.mean(confidence[mask])
            )
        )

    return float(value)


raw_brier = brier(
    raw_probs,
    y
)

raw_ece = ece(
    raw_probs,
    y
)


# ------------------------------------------------------------
# Convert probability -> log-odds.
# Temperature scaling on binary probabilities is equivalent
# to scaling these log-odds.
# ------------------------------------------------------------

p_tensor = torch.tensor(
    p_neoplastic,
    dtype=torch.float64
)

y_tensor = torch.tensor(
    y,
    dtype=torch.long
)

logits = torch.stack(
    [
        torch.log1p(-p_tensor),
        torch.log(p_tensor)
    ],
    dim=1
)


temperature = torch.nn.Parameter(
    torch.tensor(
        [1.0],
        dtype=torch.float64
    )
)

optimizer = torch.optim.LBFGS(
    [temperature],
    lr=0.01,
    max_iter=100,
    tolerance_grad=1e-9,
    tolerance_change=1e-12
)


def closure():

    optimizer.zero_grad()

    T = torch.clamp(
        temperature,
        min=0.05,
        max=20.0
    )

    loss = F.cross_entropy(
        logits / T,
        y_tensor
    )

    loss.backward()

    return loss


print()
print("Optimizing temperature...")

optimizer.step(
    closure
)

T = float(
    torch.clamp(
        temperature,
        min=0.05,
        max=20.0
    ).detach().item()
)


calibrated_probs = torch.softmax(
    logits / T,
    dim=1
).detach().numpy()

cal_pred = np.argmax(
    calibrated_probs,
    axis=1
)

cal_accuracy = float(
    np.mean(
        cal_pred == y
    )
)

cal_nll = float(
    log_loss(
        y,
        calibrated_probs,
        labels=[0, 1]
    )
)

cal_brier = brier(
    calibrated_probs,
    y
)

cal_ece = ece(
    calibrated_probs,
    y
)


# ------------------------------------------------------------
# Save predictions
# ------------------------------------------------------------

out_df = df.copy()

out_df["raw_Normal"] = raw_probs[:, 0]
out_df["raw_Neoplastic"] = raw_probs[:, 1]

out_df["raw_prediction"] = [
    CLASS_NAMES[i]
    for i in raw_pred
]

out_df["calibrated_Normal"] = (
    calibrated_probs[:, 0]
)

out_df["calibrated_Neoplastic"] = (
    calibrated_probs[:, 1]
)

out_df["calibrated_prediction"] = [
    CLASS_NAMES[i]
    for i in cal_pred
]

os.makedirs(
    OUT_DIR,
    exist_ok=True
)

out_df.to_csv(
    CAL_PRED_CSV,
    index=False
)


# ------------------------------------------------------------
# Save calibration
# ------------------------------------------------------------

calibration = {

    "model":
        "Neoplastic ResNet18 Group-Aware 5-Fold",

    "source_prediction_file":
        PRED_CSV,

    "validation_samples":
        int(len(y)),

    "folds":
        sorted(
            df["fold"]
            .unique()
            .astype(int)
            .tolist()
        ),

    "classes":
        CLASS_NAMES,

    "calibration_method":
        "Temperature Scaling",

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


print()
print("=" * 70)
print("NEOPLASTIC CALIBRATION COMPLETE")
print("=" * 70)

print()
print("Validation samples :", len(y))
print("Temperature        :", f"{T:.6f}")

print()
print("RAW")
print(f"Accuracy : {raw_accuracy:.6f}")
print(f"NLL      : {raw_nll:.6f}")
print(f"Brier    : {raw_brier:.6f}")
print(f"ECE      : {raw_ece:.6f}")

print()
print("CALIBRATED")
print(f"Accuracy : {cal_accuracy:.6f}")
print(f"NLL      : {cal_nll:.6f}")
print(f"Brier    : {cal_brier:.6f}")
print(f"ECE      : {cal_ece:.6f}")

print()
print("Calibration file:")
print(CAL_JSON)

print()
print("Validation predictions:")
print(CAL_PRED_CSV)

print()
print("=" * 70)

