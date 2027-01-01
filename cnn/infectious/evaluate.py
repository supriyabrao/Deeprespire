# ============================================================
# INFECTIOUS DISEASE - RESNET18
# COMPLETE MODEL EVALUATION
# ============================================================

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18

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
# CONFIGURATION
# ============================================================

TEST_CSV = r"D:\infectious\test_manifest.csv"

MODEL_PATH = r"D:\infectious\models\infectious_resnet18_best.pth"

RESULT_DIR = r"D:\infectious\resnet18_results"

os.makedirs(RESULT_DIR, exist_ok=True)

BATCH_SIZE = 8
NUM_CLASSES = 3

CLASS_NAMES = [
    "Healthy",
    "Pneumonia",
    "COVID-19"
]


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\n========================================")
print("INFECTIOUS RESNET18 - MODEL EVALUATION")
print("========================================")

print("Device:", device)

print("\nTest CSV:")
print(TEST_CSV)

print("\nModel:")
print(MODEL_PATH)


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

        x = np.load(row["spectrogram_path"])

        x = torch.tensor(
            x,
            dtype=torch.float32
        )

        # [128, 626] -> [1, 128, 626]
        x = x.unsqueeze(0)

        y = torch.tensor(
            int(row["label"]),
            dtype=torch.long
        )

        return x, y


# ============================================================
# LOAD TEST DATA
# ============================================================

test_dataset = SpectrogramDataset(TEST_CSV)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\n========================================")
print("TEST DATA")
print("========================================")

print("Test samples:", len(test_dataset))

print("\nClass distribution:")

print(
    test_dataset.df["label"]
    .value_counts()
    .sort_index()
)


# ============================================================
# MODEL
# ============================================================

model = resnet18(weights=None)

model.conv1 = nn.Conv2d(
    in_channels=1,
    out_channels=64,
    kernel_size=7,
    stride=2,
    padding=3,
    bias=False
)

model.fc = nn.Linear(
    model.fc.in_features,
    NUM_CLASSES
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model = model.to(device)

model.eval()

print("\n========================================")
print("MODEL LOADED")
print("========================================")

print("ResNet18")
print("Input channels: 1")
print("Classes:", NUM_CLASSES)


# ============================================================
# PREDICTION
# ============================================================

all_labels = []
all_predictions = []
all_probabilities = []

criterion = nn.CrossEntropyLoss()

total_loss = 0.0

with torch.no_grad():

    for x, y in test_loader:

        x = x.to(device)
        y = y.to(device)

        outputs = model(x)

        loss = criterion(
            outputs,
            y
        )

        total_loss += loss.item()

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        all_labels.extend(
            y.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


y_true = np.array(all_labels)

y_pred = np.array(all_predictions)

y_prob = np.array(all_probabilities)

test_loss = total_loss / len(test_loader)


# ============================================================
# BASIC METRICS
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision_macro = precision_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

recall_macro = recall_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

f1_macro = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    y_true,
    y_pred
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(NUM_CLASSES)
)


# ============================================================
# PER-CLASS SENSITIVITY / SPECIFICITY
# ============================================================

per_class_results = []

for i, class_name in enumerate(CLASS_NAMES):

    TP = cm[i, i]

    FN = cm[i, :].sum() - TP

    FP = cm[:, i].sum() - TP

    TN = cm.sum() - (
        TP + FN + FP
    )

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

    per_class_results.append({

        "Class": class_name,

        "Support": int(
            (y_true == i).sum()
        ),

        "TP": int(TP),

        "TN": int(TN),

        "FP": int(FP),

        "FN": int(FN),

        "Sensitivity_Recall": sensitivity,

        "Specificity": specificity,

        "PPV_Precision": ppv,

        "NPV": npv
    })


per_class_df = pd.DataFrame(
    per_class_results
)


# ============================================================
# ROC-AUC
# ============================================================

try:

    roc_auc_macro = roc_auc_score(
        y_true,
        y_prob,
        multi_class="ovr",
        average="macro"
    )

    roc_auc_weighted = roc_auc_score(
        y_true,
        y_prob,
        multi_class="ovr",
        average="weighted"
    )

except ValueError:

    roc_auc_macro = np.nan
    roc_auc_weighted = np.nan


# Per-class ROC-AUC

roc_auc_per_class = []

for i, class_name in enumerate(CLASS_NAMES):

    binary_true = (
        y_true == i
    ).astype(int)

    try:

        class_auc = roc_auc_score(
            binary_true,
            y_prob[:, i]
        )

    except ValueError:

        class_auc = np.nan

    roc_auc_per_class.append({

        "Class": class_name,

        "ROC_AUC": class_auc
    })


roc_auc_df = pd.DataFrame(
    roc_auc_per_class
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(
    report
).transpose()


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n========================================")
print("FINAL TEST EVALUATION")
print("========================================")

print(
    f"Test Loss          : {test_loss:.4f}"
)

print(
    f"Accuracy            : {accuracy:.4f}"
)

print(
    f"Macro Precision     : {precision_macro:.4f}"
)

print(
    f"Macro Recall        : {recall_macro:.4f}"
)

print(
    f"Macro F1            : {f1_macro:.4f}"
)

print(
    f"Balanced Accuracy   : {balanced_acc:.4f}"
)

print(
    f"Macro ROC-AUC       : {roc_auc_macro:.4f}"
)

print(
    f"Weighted ROC-AUC    : {roc_auc_weighted:.4f}"
)


# ============================================================
# PER-CLASS RESULTS
# ============================================================

print("\n========================================")
print("PER-CLASS EVALUATION")
print("========================================")

print(
    per_class_df[
        [
            "Class",
            "Support",
            "Sensitivity_Recall",
            "Specificity",
            "PPV_Precision",
            "NPV"
        ]
    ].to_string(index=False)
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n========================================")
print("CONFUSION MATRIX")
print("========================================")

print(cm)


# ============================================================
# ROC-AUC
# ============================================================

print("\n========================================")
print("ROC-AUC")
print("========================================")

print(
    roc_auc_df.to_string(index=False)
)


# ============================================================
# SAVE SUMMARY METRICS
# ============================================================

metrics_df = pd.DataFrame({

    "Metric": [

        "Test Loss",
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
        "Balanced Accuracy",
        "Macro ROC-AUC",
        "Weighted ROC-AUC"
    ],

    "Value": [

        test_loss,
        accuracy,
        precision_macro,
        recall_macro,
        f1_macro,
        balanced_acc,
        roc_auc_macro,
        roc_auc_weighted
    ]
})


metrics_path = os.path.join(
    RESULT_DIR,
    "infectious_resnet18_evaluation_metrics.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)


# ============================================================
# SAVE PER-CLASS METRICS
# ============================================================

per_class_path = os.path.join(
    RESULT_DIR,
    "infectious_resnet18_per_class_metrics.csv"
)

per_class_df.to_csv(
    per_class_path,
    index=False
)


# ============================================================
# SAVE ROC-AUC
# ============================================================

roc_auc_path = os.path.join(
    RESULT_DIR,
    "infectious_resnet18_roc_auc.csv"
)

roc_auc_df.to_csv(
    roc_auc_path,
    index=False
)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_path = os.path.join(
    RESULT_DIR,
    "infectious_resnet18_classification_report.csv"
)

report_df.to_csv(
    report_path
)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

cm_path = os.path.join(
    RESULT_DIR,
    "infectious_resnet18_confusion_matrix.csv"
)

cm_df.to_csv(
    cm_path
)


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

pred_df = test_dataset.df.copy()

pred_df["true_label"] = y_true

pred_df["predicted_label"] = y_pred

pred_df["true_class"] = [
    CLASS_NAMES[i]
    for i in y_true
]

pred_df["predicted_class"] = [
    CLASS_NAMES[i]
    for i in y_pred
]

for i, class_name in enumerate(CLASS_NAMES):

    pred_df[
        f"prob_{class_name}"
    ] = y_prob[:, i]


pred_path = os.path.join(
    RESULT_DIR,
    "infectious_resnet18_evaluation_predictions.csv"
)

pred_df.to_csv(
    pred_path,
    index=False
)


# ============================================================
# NORMALIZED CONFUSION MATRIX
# ============================================================

cm_normalized = (
    cm.astype(float) /
    cm.sum(axis=1, keepdims=True)
)

cm_normalized[
    np.isnan(cm_normalized)
] = 0


cm_norm_df = pd.DataFrame(
    cm_normalized,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

cm_norm_path = os.path.join(
    RESULT_DIR,
    "infectious_resnet18_normalized_confusion_matrix.csv"
)

cm_norm_df.to_csv(
    cm_norm_path
)


# ============================================================
# PLOT CONFUSION MATRIX
# ============================================================

plt.figure(
    figsize=(7, 6)
)

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "Infectious Disease - ResNet18\nConfusion Matrix"
)

plt.colorbar()

plt.xticks(
    np.arange(NUM_CLASSES),
    CLASS_NAMES,
    rotation=30,
    ha="right"
)

plt.yticks(
    np.arange(NUM_CLASSES),
    CLASS_NAMES
)

plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "True Class"
)

for i in range(NUM_CLASSES):

    for j in range(NUM_CLASSES):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

cm_plot_path = os.path.join(
    RESULT_DIR,
    "infectious_resnet18_confusion_matrix.png"
)

plt.savefig(
    cm_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# ROC CURVES
# ============================================================

plt.figure(
    figsize=(8, 7)
)

for i, class_name in enumerate(CLASS_NAMES):

    binary_true = (
        y_true == i
    ).astype(int)

    try:

        fpr, tpr, _ = roc_curve(
            binary_true,
            y_prob[:, i]
        )

        roc_auc = auc(
            fpr,
            tpr
        )

        plt.plot(
            fpr,
            tpr,
            label=f"{class_name} (AUC={roc_auc:.4f})"
        )

    except ValueError:

        pass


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
    "Infectious Disease - ResNet18 ROC Curves"
)

plt.legend(
    loc="lower right"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()

roc_plot_path = os.path.join(
    RESULT_DIR,
    "infectious_resnet18_roc_curves.png"
)

plt.savefig(
    roc_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# FINAL
# ============================================================

print("\n========================================")
print("EVALUATION COMPLETE")
print("========================================")

print("\nResults saved to:")

print(
    RESULT_DIR
)

print("\nFiles:")

print(
    metrics_path
)

print(
    per_class_path
)

print(
    roc_auc_path
)

print(
    report_path
)

print(
    cm_path
)

print(
    pred_path
)

print(
    cm_norm_path
)

print(
    cm_plot_path
)

print(
    roc_plot_path
)

print("\n========================================")