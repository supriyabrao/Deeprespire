import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    auc
)

import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

TEST_CSV = r"D:\infectious\test_manifest.csv"

MODEL_PATH = r"D:\infectious\models\infectious_cnn_best.pth"

OUTPUT_DIR = r"D:\infectious\cnn_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

BATCH_SIZE = 32
NUM_CLASSES = 3

CLASS_NAMES = [
    "Healthy",
    "Pneumonia",
    "COVID-19"
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


print("=" * 60)
print("INFECTIOUS CNN - MODEL EVALUATION")
print("=" * 60)

print("Device:", DEVICE)

print("\nTest CSV:")
print(TEST_CSV)

print("\nModel:")
print(MODEL_PATH)


# ============================================================
# DATASET
# ============================================================

class SpectrogramDataset(Dataset):

    def __init__(self, df):

        self.df = df.reset_index(drop=True)

    def __len__(self):

        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        # ----------------------------------------------------
        # IMPORTANT:
        # This assumes spectrogram_path is present in the
        # manifest, as used by the training pipeline.
        # ----------------------------------------------------

        spec_path = row["spectrogram_path"]

        x = np.load(spec_path).astype(np.float32)

        # Ensure 2D -> 1 x H x W
        if x.ndim == 2:
            x = np.expand_dims(x, axis=0)

        x = torch.tensor(x, dtype=torch.float32)

        y = int(row["label"])

        return x, y


# ============================================================
# LOAD TEST DATA
# ============================================================

test_df = pd.read_csv(TEST_CSV)

print("\n" + "=" * 60)
print("TEST DATA")
print("=" * 60)

print("Test samples:", len(test_df))

print("\nClass distribution:")
print(test_df["label"].value_counts().sort_index())

print("\nManifest columns:")
print(list(test_df.columns))


# ============================================================
# DATA LOADER
# ============================================================

test_dataset = SpectrogramDataset(test_df)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# CNN MODEL
# ============================================================

class CNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                1, 32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                32, 64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                64, 128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                128, 256,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(256),

            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(0.5),

            nn.Linear(
                256,
                128
            ),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                128,
                NUM_CLASSES
            )
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# ============================================================
# LOAD MODEL
# ============================================================

model = CNN().to(DEVICE)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(state_dict)

model.eval()

print("\n" + "=" * 60)
print("MODEL LOADED")
print("=" * 60)

print("CNN")
print("Input channels: 1")
print("Classes:", NUM_CLASSES)


# ============================================================
# EVALUATION
# ============================================================

criterion = nn.CrossEntropyLoss()

all_labels = []
all_predictions = []
all_probabilities = []

total_loss = 0.0
total_samples = 0


print("\n" + "=" * 60)
print("FINAL TEST EVALUATION")
print("=" * 60)


with torch.no_grad():

    for x, y in test_loader:

        x = x.to(DEVICE)
        y = y.to(DEVICE)

        outputs = model(x)

        loss = criterion(outputs, y)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        batch_size = y.size(0)

        total_loss += loss.item() * batch_size

        total_samples += batch_size

        all_labels.extend(
            y.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


all_labels = np.array(all_labels)

all_predictions = np.array(all_predictions)

all_probabilities = np.array(
    all_probabilities
)


test_loss = total_loss / total_samples


# ============================================================
# OVERALL METRICS
# ============================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

macro_precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    all_labels,
    all_predictions
)


# ROC-AUC
try:

    macro_roc_auc = roc_auc_score(
        all_labels,
        all_probabilities,
        multi_class="ovr",
        average="macro"
    )

    weighted_roc_auc = roc_auc_score(
        all_labels,
        all_probabilities,
        multi_class="ovr",
        average="weighted"
    )

except Exception:

    macro_roc_auc = np.nan
    weighted_roc_auc = np.nan


print(f"Test Loss          : {test_loss:.4f}")
print(f"Accuracy            : {accuracy:.4f}")
print(f"Macro Precision     : {macro_precision:.4f}")
print(f"Macro Recall        : {macro_recall:.4f}")
print(f"Macro F1            : {macro_f1:.4f}")
print(f"Balanced Accuracy   : {balanced_acc:.4f}")
print(f"Macro ROC-AUC       : {macro_roc_auc:.4f}")
print(f"Weighted ROC-AUC    : {weighted_roc_auc:.4f}")


# ============================================================
# PER-CLASS METRICS
# ============================================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1, 2]
)

per_class_rows = []


for i, class_name in enumerate(CLASS_NAMES):

    TP = cm[i, i]

    FN = cm[i, :].sum() - TP

    FP = cm[:, i].sum() - TP

    TN = cm.sum() - TP - FN - FP

    sensitivity = (
        TP / (TP + FN)
        if (TP + FN) > 0
        else 0
    )

    specificity = (
        TN / (TN + FP)
        if (TN + FP) > 0
        else 0
    )

    ppv = (
        TP / (TP + FP)
        if (TP + FP) > 0
        else 0
    )

    npv = (
        TN / (TN + FN)
        if (TN + FN) > 0
        else 0
    )

    per_class_rows.append({

        "Class": class_name,

        "Support": int(
            (all_labels == i).sum()
        ),

        "Sensitivity_Recall":
            sensitivity,

        "Specificity":
            specificity,

        "PPV_Precision":
            ppv,

        "NPV":
            npv
    })


per_class_df = pd.DataFrame(
    per_class_rows
)


print("\n" + "=" * 60)
print("PER-CLASS EVALUATION")
print("=" * 60)

print(
    per_class_df.to_string(
        index=False
    )
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    all_labels,
    all_predictions,
    labels=[0, 1, 2],
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()


print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(cm)


# ============================================================
# ROC-AUC PER CLASS
# ============================================================

roc_rows = []

for i, class_name in enumerate(CLASS_NAMES):

    binary_true = (
        all_labels == i
    ).astype(int)

    try:

        class_auc = roc_auc_score(
            binary_true,
            all_probabilities[:, i]
        )

    except Exception:

        class_auc = np.nan

    roc_rows.append({

        "Class": class_name,

        "ROC_AUC": class_auc
    })


roc_df = pd.DataFrame(
    roc_rows
)


print("\n" + "=" * 60)
print("ROC-AUC")
print("=" * 60)

print(
    roc_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE METRICS
# ============================================================

metrics_df = pd.DataFrame([{

    "Test_Loss": test_loss,

    "Accuracy": accuracy,

    "Macro_Precision":
        macro_precision,

    "Macro_Recall":
        macro_recall,

    "Macro_F1":
        macro_f1,

    "Balanced_Accuracy":
        balanced_acc,

    "Macro_ROC_AUC":
        macro_roc_auc,

    "Weighted_ROC_AUC":
        weighted_roc_auc

}])


metrics_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "infectious_cnn_evaluation_metrics.csv"
    ),
    index=False
)


per_class_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "infectious_cnn_per_class_metrics.csv"
    ),
    index=False
)


roc_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "infectious_cnn_roc_auc.csv"
    ),
    index=False
)


report_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "infectious_cnn_classification_report.csv"
    )
)


pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "infectious_cnn_confusion_matrix.csv"
    )
)


# ============================================================
# NORMALIZED CONFUSION MATRIX
# ============================================================

cm_normalized = (
    cm.astype(float)
    /
    cm.sum(axis=1, keepdims=True)
)

cm_normalized = np.nan_to_num(
    cm_normalized
)


pd.DataFrame(
    cm_normalized,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "infectious_cnn_normalized_confusion_matrix.csv"
    )
)


# ============================================================
# TEST PREDICTIONS
# ============================================================

prediction_df = test_df.copy()

prediction_df["true_label"] = all_labels

prediction_df["predicted_label"] = all_predictions

prediction_df["predicted_class"] = [
    CLASS_NAMES[x]
    for x in all_predictions
]

for i, class_name in enumerate(CLASS_NAMES):

    prediction_df[
        f"prob_{class_name}"
    ] = all_probabilities[:, i]


prediction_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "infectious_cnn_evaluation_predictions.csv"
    ),
    index=False
)


# ============================================================
# CONFUSION MATRIX FIGURE
# ============================================================

plt.figure(
    figsize=(7, 6)
)

plt.imshow(cm)

plt.title(
    "Infectious CNN - Confusion Matrix"
)

plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "True Class"
)

plt.xticks(
    range(NUM_CLASSES),
    CLASS_NAMES,
    rotation=30
)

plt.yticks(
    range(NUM_CLASSES),
    CLASS_NAMES
)

for i in range(NUM_CLASSES):

    for j in range(NUM_CLASSES):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "infectious_cnn_confusion_matrix.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# ROC CURVES
# ============================================================

plt.figure(
    figsize=(8, 6)
)

for i, class_name in enumerate(CLASS_NAMES):

    binary_true = (
        all_labels == i
    ).astype(int)

    fpr, tpr, _ = roc_curve(
        binary_true,
        all_probabilities[:, i]
    )

    class_auc = auc(
        fpr,
        tpr
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{class_name} (AUC={class_auc:.3f})"
    )


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "Infectious CNN - ROC Curves"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "infectious_cnn_roc_curves.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 60)
print("INFECTIOUS CNN EVALUATION COMPLETE")
print("=" * 60)

print("\nResults saved to:")

print(OUTPUT_DIR)

print("\nFiles:")

for filename in sorted(
    os.listdir(OUTPUT_DIR)
):

    print(
        os.path.join(
            OUTPUT_DIR,
            filename
        )
    )

print("\n" + "=" * 60)