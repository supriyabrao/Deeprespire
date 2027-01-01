import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import librosa
from sklearn.metrics import log_loss

BASE = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\vascular_dataset-20260904T082216Z-1-001\vascular_dataset"
MODEL_PATH = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\models\vascular\vascular_resnet18_best.pth"
VAL_CSV = os.path.join(BASE, "val_manifest.csv")
SIGNALS_PATH = os.path.join(BASE, "vascular_signals.npy")
LABELS_PATH = os.path.join(BASE, "vascular_labels.npy")

OUT_DIR = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\models\vascular"
CAL_JSON = os.path.join(OUT_DIR, "temperature_calibration.json")
PRED_CSV = os.path.join(OUT_DIR, "validation_calibration_predictions.csv")

DEVICE = torch.device("cpu")
CLASS_NAMES = ["Healthy", "Pulmonary_Hypertension"]


def fit_length(y, target):
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)), mode="constant")
    return y[:target]


def make_logmel(y):
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=2000,
        n_fft=256,
        hop_length=64,
        n_mels=128,
        fmin=20,
        fmax=1000,
        power=2.0
    )
    return librosa.power_to_db(
        mel,
        ref=np.max
    ).astype(np.float32)


def minmax_normalize(x):
    xmin = float(x.min())
    xmax = float(x.max())
    return (
        (x - xmin) /
        (xmax - xmin + 1e-8)
    ).astype(np.float32)


def ece(probs, y, bins=10):
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    correct = pred == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0

    for i in range(bins):
        lo = edges[i]
        hi = edges[i + 1]

        if i == bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)

        if not np.any(mask):
            continue

        total += (
            np.mean(mask) *
            abs(
                np.mean(correct[mask]) -
                np.mean(conf[mask])
            )
        )

    return float(total)


def brier(probs, y):
    one_hot = np.eye(2)[y]
    return float(
        np.mean(
            np.sum(
                (probs - one_hot) ** 2,
                axis=1
            )
        )
    )


def build_model():
    model = __import__("torchvision").models.resnet18(
        weights=None
    )

    model.conv1 = nn.Conv2d(
        1,
        64,
        kernel_size=7,
        stride=2,
        padding=3,
        bias=False
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        2
    )

    return model


print()
print("=" * 70)
print("VASCULAR RESNET18 - TEMPERATURE CALIBRATION")
print("=" * 70)

for p in [VAL_CSV, SIGNALS_PATH, LABELS_PATH, MODEL_PATH]:
    if not os.path.exists(p):
        raise FileNotFoundError(p)

manifest = pd.read_csv(VAL_CSV)
signals = np.load(SIGNALS_PATH)
labels = np.load(LABELS_PATH)

print()
print("Validation samples :", len(manifest))
print("Signals shape      :", signals.shape)
print("Labels shape       :", labels.shape)
print("Label distribution :", np.unique(labels, return_counts=True))

model = build_model()

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint

clean = {}
for k, v in state_dict.items():
    if isinstance(v, torch.Tensor):
        clean[k[7:] if k.startswith("module.") else k] = v

model.load_state_dict(clean, strict=True)
model.to(DEVICE)
model.eval()

all_logits = []
true_labels = []
segment_ids = []

print()
print("Generating validation predictions...")

for _, row in manifest.iterrows():

    sid = int(row["segment_id"])

    signal = np.asarray(
        signals[sid],
        dtype=np.float32
    )

    signal = fit_length(
        signal,
        2312
    )

    feature = make_logmel(
        signal
    )

    if feature.shape[1] < 37:
        feature = np.pad(
            feature,
            (
                (0, 0),
                (0, 37 - feature.shape[1])
            ),
            mode="constant"
        )

    feature = feature[:, :37]
    feature = minmax_normalize(feature)

    if feature.shape != (128, 37):
        raise RuntimeError(
            f"Unexpected feature shape: {feature.shape}"
        )

    x = torch.from_numpy(
        feature
    ).unsqueeze(0).unsqueeze(0).float()

    with torch.no_grad():
        logits = model(x)

    all_logits.append(
        logits.cpu().numpy()[0]
    )

    true_labels.append(
        int(row["label"])
    )

    segment_ids.append(
        sid
    )

logits = np.asarray(all_logits, dtype=np.float64)
y = np.asarray(true_labels, dtype=int)

raw_probs = torch.softmax(
    torch.tensor(logits, dtype=torch.float64),
    dim=1
).numpy()

raw_pred = np.argmax(raw_probs, axis=1)

raw_acc = float(np.mean(raw_pred == y))
raw_nll = float(log_loss(y, raw_probs, labels=[0, 1]))
raw_brier = brier(raw_probs, y)
raw_ece = ece(raw_probs, y)

print()
print("Optimizing temperature...")

logits_t = torch.tensor(
    logits,
    dtype=torch.float64
)

targets_t = torch.tensor(
    y,
    dtype=torch.long
)

temperature = nn.Parameter(
    torch.tensor(
        [1.0],
        dtype=torch.float64
    )
)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.LBFGS(
    [temperature],
    lr=0.01,
    max_iter=100,
    tolerance_grad=1e-9,
    tolerance_change=1e-12
)


def closure():
    optimizer.zero_grad()

    t = torch.clamp(
        temperature,
        min=0.05,
        max=20.0
    )

    loss = criterion(
        logits_t / t,
        targets_t
    )

    loss.backward()
    return loss


optimizer.step(closure)

T = float(
    torch.clamp(
        temperature,
        min=0.05,
        max=20.0
    ).detach().item()
)

cal_probs = torch.softmax(
    logits_t / T,
    dim=1
).detach().numpy()

cal_pred = np.argmax(
    cal_probs,
    axis=1
)

cal_acc = float(np.mean(cal_pred == y))
cal_nll = float(log_loss(y, cal_probs, labels=[0, 1]))
cal_brier = brier(cal_probs, y)
cal_ece = ece(cal_probs, y)

pred_df = pd.DataFrame({
    "segment_id": segment_ids,
    "true_label": y,
    "raw_predicted_label": [
        CLASS_NAMES[i] for i in raw_pred
    ],
    "raw_Healthy": raw_probs[:, 0],
    "raw_Pulmonary_Hypertension": raw_probs[:, 1],
    "calibrated_predicted_label": [
        CLASS_NAMES[i] for i in cal_pred
    ],
    "calibrated_Healthy": cal_probs[:, 0],
    "calibrated_Pulmonary_Hypertension": cal_probs[:, 1]
})

pred_df.to_csv(
    PRED_CSV,
    index=False
)

calibration = {
    "model": "Vascular ResNet18",
    "model_path": MODEL_PATH,
    "validation_manifest": VAL_CSV,
    "validation_samples": int(len(y)),
    "classes": CLASS_NAMES,
    "temperature": T,
    "calibration_method": "Temperature Scaling",
    "raw": {
        "accuracy": raw_acc,
        "nll": raw_nll,
        "brier": raw_brier,
        "ece": raw_ece
    },
    "calibrated": {
        "accuracy": cal_acc,
        "nll": cal_nll,
        "brier": cal_brier,
        "ece": cal_ece
    }
}

os.makedirs(OUT_DIR, exist_ok=True)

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
print("VASCULAR CALIBRATION COMPLETE")
print("=" * 70)

print()
print("Validation samples :", len(y))
print("Temperature        :", f"{T:.6f}")

print()
print("RAW")
print("Accuracy :", f"{raw_acc:.6f}")
print("NLL      :", f"{raw_nll:.6f}")
print("Brier    :", f"{raw_brier:.6f}")
print("ECE      :", f"{raw_ece:.6f}")

print()
print("CALIBRATED")
print("Accuracy :", f"{cal_acc:.6f}")
print("NLL      :", f"{cal_nll:.6f}")
print("Brier    :", f"{cal_brier:.6f}")
print("ECE      :", f"{cal_ece:.6f}")

print()
print("Calibration file:")
print(CAL_JSON)

print()
print("Validation predictions:")
print(PRED_CSV)

print()
print("=" * 70)

