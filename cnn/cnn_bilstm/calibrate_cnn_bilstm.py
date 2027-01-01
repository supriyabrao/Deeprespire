import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import log_loss

from cnn_bilstm_model import CNNBiLSTM

PROJECT_ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
VALID_CSV = os.path.join(PROJECT_ROOT, "datasets", "validation.csv")
FEATURE_ROOT = os.path.join(PROJECT_ROOT, "datasets", "logmel")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "cnn_bilstm", "best_cnn_bilstm.pth")
OUT_JSON = os.path.join(PROJECT_ROOT, "models", "cnn_bilstm", "temperature_calibration.json")

LABEL_MAP = {"Healthy": 0, "Asthma": 1, "COPD": 2}
CLASS_NAMES = ["Healthy", "Asthma", "COPD"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class LogMelDataset(Dataset):
    def __init__(self, csv_file, feature_root):
        self.df = pd.read_csv(csv_file)
        self.feature_root = feature_root

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        relative_path = str(row["feature_path"]).replace("\\", os.sep)
        feature_path = os.path.join(self.feature_root, relative_path)

        feature = np.load(feature_path)

        if feature.shape != (128, 128):
            raise ValueError(f"Unexpected feature shape {feature.shape}: {feature_path}")

        x = torch.tensor(feature, dtype=torch.float32).unsqueeze(0)
        y = torch.tensor(LABEL_MAP[row["label"]], dtype=torch.long)

        return x, y

def ece_score(probs, targets, n_bins=10):
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == targets)

    ece = 0.0
    n = len(targets)

    for lower in np.linspace(0.0, 1.0, n_bins, endpoint=False):
        upper = lower + 1.0 / n_bins
        mask = (confidences > lower) & (confidences <= upper)

        if not np.any(mask):
            continue

        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)

    return float(ece)

def temperature_scale(logits, temperature):
    return torch.softmax(logits / temperature, dim=1)

# ------------------------------------------------------------
# Load validation data
# ------------------------------------------------------------
dataset = LogMelDataset(VALID_CSV, FEATURE_ROOT)
loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

# ------------------------------------------------------------
# Load model
# ------------------------------------------------------------
model = CNNBiLSTM(num_classes=3).to(device)

checkpoint = torch.load(MODEL_PATH, map_location=device)

if "model_state_dict" not in checkpoint:
    raise ValueError("Checkpoint does not contain model_state_dict.")

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# ------------------------------------------------------------
# Generate validation logits
# ------------------------------------------------------------
all_logits = []
all_targets = []

with torch.no_grad():
    for features, labels in loader:
        features = features.to(device)

        logits = model(features)

        all_logits.append(logits.cpu())
        all_targets.append(labels)

logits = torch.cat(all_logits, dim=0)
targets = torch.cat(all_targets, dim=0)

raw_probs = torch.softmax(logits, dim=1).numpy()
y_true = targets.numpy()

# ------------------------------------------------------------
# Optimize temperature using validation NLL
# ------------------------------------------------------------
temperature = nn.Parameter(torch.ones(1, device=device))

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.LBFGS(
    [temperature],
    lr=0.01,
    max_iter=100,
    tolerance_grad=1e-7,
    tolerance_change=1e-9
)

logits_device = logits.to(device)
targets_device = targets.to(device)

def closure():
    optimizer.zero_grad()

    # Keep temperature positive
    t = torch.clamp(temperature, min=0.05, max=20.0)

    loss = criterion(logits_device / t, targets_device)
    loss.backward()

    return loss

optimizer.step(closure)

T = float(torch.clamp(temperature, min=0.05, max=20.0).detach().cpu().item())

calibrated_probs = temperature_scale(logits_device, T).detach().cpu().numpy()

# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------
raw_nll = log_loss(y_true, raw_probs, labels=[0, 1, 2])
cal_nll = log_loss(y_true, calibrated_probs, labels=[0, 1, 2])

raw_brier = float(np.mean(np.sum((raw_probs - np.eye(3)[y_true]) ** 2, axis=1)))
cal_brier = float(np.mean(np.sum((calibrated_probs - np.eye(3)[y_true]) ** 2, axis=1)))

raw_ece = ece_score(raw_probs, y_true)
cal_ece = ece_score(calibrated_probs, y_true)

raw_acc = float((raw_probs.argmax(axis=1) == y_true).mean())
cal_acc = float((calibrated_probs.argmax(axis=1) == y_true).mean())

# ------------------------------------------------------------
# Save calibration parameters
# ------------------------------------------------------------
output = {
    "model": "Obstructive CNN-BiLSTM",
    "classes": CLASS_NAMES,
    "validation_samples": int(len(y_true)),
    "temperature": T,
    "raw": {
        "accuracy": raw_acc,
        "nll": float(raw_nll),
        "brier": raw_brier,
        "ece": raw_ece
    },
    "calibrated": {
        "accuracy": cal_acc,
        "nll": float(cal_nll),
        "brier": cal_brier,
        "ece": cal_ece
    }
}

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2)

print("=" * 70)
print("OBSTRUCTIVE CNN-BILSTM TEMPERATURE CALIBRATION")
print("=" * 70)
print(f"Validation samples : {len(y_true)}")
print(f"Temperature        : {T:.6f}")
print()
print("RAW")
print(f"Accuracy           : {raw_acc:.6f}")
print(f"NLL                : {raw_nll:.6f}")
print(f"Brier              : {raw_brier:.6f}")
print(f"ECE                : {raw_ece:.6f}")
print()
print("CALIBRATED")
print(f"Accuracy           : {cal_acc:.6f}")
print(f"NLL                : {cal_nll:.6f}")
print(f"Brier              : {cal_brier:.6f}")
print(f"ECE                : {cal_ece:.6f}")
print()
print(f"Saved to           : {OUT_JSON}")
print("=" * 70)
