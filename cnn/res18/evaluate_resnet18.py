"""
============================================================
LUNGBEAT-DLBEA
RESNET18 EVALUATION
============================================================

Evaluates the BEST ResNet18 checkpoint on the independent
128-sample test set.

Classes:
    Healthy
    Asthma
    COPD
============================================================
"""

import os

import numpy as np
import pandas as pd

import torch

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    cohen_kappa_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

import matplotlib.pyplot as plt

from model import ResNet18Model


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

DATASET_ROOT = os.path.join(
    PROJECT_ROOT,
    "datasets"
)

FEATURE_ROOT = os.path.join(
    DATASET_ROOT,
    "logmel"
)

TEST_CSV = os.path.join(
    DATASET_ROOT,
    "test.csv"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "resnet18",
    "best_resnet18.pth"
)

RESULT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "ResNet18"
)

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

CLASS_NAMES = [
    "Healthy",
    "Asthma",
    "COPD"
]

LABEL_MAP = {
    "Healthy": 0,
    "Asthma": 1,
    "COPD": 2
}

BATCH_SIZE = 16


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


print("=" * 70)
print("LUNGBEAT-DLBEA")
print("RESNET18 EVALUATION")
print("=" * 70)

print()
print("Device :", device)


# ============================================================
# VERIFY FILES
# ============================================================

print()
print("=" * 70)
print("VERIFYING FILES")
print("=" * 70)

print()
print("Test CSV:")
print(TEST_CSV)

print(
    "Exists :",
    os.path.exists(TEST_CSV)
)

print()
print("Model:")
print(MODEL_PATH)

print(
    "Exists :",
    os.path.exists(MODEL_PATH)
)


if not os.path.exists(TEST_CSV):

    raise FileNotFoundError(
        f"Test CSV not found:\n{TEST_CSV}"
    )


if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"Best ResNet18 model not found:\n"
        f"{MODEL_PATH}"
    )


# ============================================================
# TEST DATASET
# ============================================================

class LogMelTestDataset(Dataset):

    def __init__(
        self,
        csv_file,
        feature_root
    ):

        self.df = pd.read_csv(
            csv_file
        )

        self.feature_root = feature_root


    def __len__(self):

        return len(
            self.df
        )


    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[
            index
        ]

        relative_path = str(
            row["feature_path"]
        ).replace(
            "\\",
            os.sep
        )

        feature_path = os.path.join(
            self.feature_root,
            relative_path
        )

        if not os.path.exists(
            feature_path
        ):

            raise FileNotFoundError(
                f"Feature file not found:\n"
                f"{feature_path}"
            )


        feature = np.load(
            feature_path
        )


        if feature.shape != (
            128,
            128
        ):

            raise ValueError(
                f"Unexpected feature shape "
                f"{feature.shape}\n"
                f"File: {feature_path}"
            )


        feature = torch.tensor(
            feature,
            dtype=torch.float32
        )


        # Add channel dimension
        #
        # 128 x 128
        #      ↓
        # 1 x 128 x 128

        feature = feature.unsqueeze(
            0
        )


        label = LABEL_MAP[
            row["label"]
        ]


        return (
            feature,
            label
        )


# ============================================================
# LOAD TEST CSV
# ============================================================

print()
print("=" * 70)
print("LOADING TEST DATASET")
print("=" * 70)


test_df = pd.read_csv(
    TEST_CSV
)


print()
print(
    "Testing Samples :",
    len(test_df)
)


# ============================================================
# VERIFY TEST SET
# ============================================================

if len(test_df) != 128:

    raise ValueError(
        "Expected exactly 128 test samples."
    )


test_counts = (
    test_df["label"]
    .value_counts()
    .reindex(
        CLASS_NAMES,
        fill_value=0
    )
)


print()
print("Test Distribution:")

print(
    test_counts
)


expected_counts = {
    "Healthy": 12,
    "Asthma": 37,
    "COPD": 79
}


for class_name in CLASS_NAMES:

    if int(
        test_counts[class_name]
    ) != expected_counts[class_name]:

        raise ValueError(
            f"Unexpected test count for "
            f"{class_name}"
        )


print()
print(
    "TEST SET VERIFIED SUCCESSFULLY"
)


# ============================================================
# DATASET + DATALOADER
# ============================================================

test_dataset = LogMelTestDataset(
    TEST_CSV,
    FEATURE_ROOT
)


test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# LOAD BEST RESNET18 MODEL
# ============================================================

print()
print("=" * 70)
print("LOADING BEST RESNET18 MODEL")
print("=" * 70)


model = ResNet18Model(
    num_classes=3
).to(
    device
)


checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)


model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)


model.eval()


print()
print(
    "Model Loaded Successfully"
)


if "epoch" in checkpoint:

    print(
        "Best Epoch :",
        checkpoint["epoch"]
    )


if "validation_accuracy" in checkpoint:

    print(
        "Best Validation Accuracy :",
        f"{checkpoint['validation_accuracy']:.2f}%"
    )


# ============================================================
# TEST INFERENCE
# ============================================================

print()
print("=" * 70)
print("RUNNING TEST INFERENCE")
print("=" * 70)


all_predictions = []

all_probabilities = []

all_targets = []


with torch.no_grad():

    for features, labels in test_loader:

        features = features.to(
            device
        )


        outputs = model(
            features
        )


        probabilities = torch.softmax(
            outputs,
            dim=1
        )


        predictions = torch.argmax(
            probabilities,
            dim=1
        )


        all_predictions.extend(
            predictions.cpu().numpy()
        )


        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


        all_targets.extend(
            labels.numpy()
        )


y_true = np.asarray(
    all_targets
)


y_pred = np.asarray(
    all_predictions
)


y_probability = np.asarray(
    all_probabilities
)


print()
print(
    "Inference Completed Successfully"
)


print()
print(
    "Prediction Shape :",
    y_pred.shape
)


print(
    "Probability Shape :",
    y_probability.shape
)


print(
    "Target Shape     :",
    y_true.shape
)


# ============================================================
# OVERALL METRICS
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)


precision = precision_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)


recall = recall_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)


f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)


balanced_accuracy = balanced_accuracy_score(
    y_true,
    y_pred
)


mcc = matthews_corrcoef(
    y_true,
    y_pred
)


kappa = cohen_kappa_score(
    y_true,
    y_pred
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("RESNET18 TEST RESULTS")
print("=" * 70)


print()
print(
    f"Accuracy                 : {accuracy:.4f}"
)


print(
    f"Precision                : {precision:.4f}"
)


print(
    f"Recall                   : {recall:.4f}"
)


print(
    f"F1                       : {f1:.4f}"
)


print(
    f"Balanced Accuracy        : {balanced_accuracy:.4f}"
)


print(
    f"MCC                      : {mcc:.4f}"
)


print(
    f"Cohen Kappa              : {kappa:.4f}"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[
        0,
        1,
        2
    ]
)


print()
print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)


print()


print(
    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )
)


# ============================================================
# SENSITIVITY / SPECIFICITY
# ============================================================

print()
print("=" * 70)
print("SENSITIVITY / SPECIFICITY")
print("=" * 70)


sensitivity = []

specificity = []


for i, class_name in enumerate(
    CLASS_NAMES
):

    tp = cm[i, i]


    fn = (
        cm[i, :].sum()
        - tp
    )


    fp = (
        cm[:, i].sum()
        - tp
    )


    tn = (
        cm.sum()
        - tp
        - fn
        - fp
    )


    sens = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0
    )


    spec = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )


    sensitivity.append(
        sens
    )


    specificity.append(
        spec
    )


    print(
        f"{class_name:<12}: "
        f"Sensitivity = {sens:.4f}    "
        f"Specificity = {spec:.4f}"
    )


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report_dict = classification_report(
    y_true,
    y_pred,
    labels=[
        0,
        1,
        2
    ],
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)


report_df = pd.DataFrame(
    report_dict
).transpose()


# ============================================================
# ROC-AUC
# ============================================================

print()
print("=" * 70)
print("ROC-AUC")
print("=" * 70)


roc_auc_values = {}


for i, class_name in enumerate(
    CLASS_NAMES
):

    binary_true = (
        y_true == i
    ).astype(int)


    auc_value = roc_auc_score(
        binary_true,
        y_probability[:, i]
    )


    roc_auc_values[class_name] = (
        auc_value
    )


    print(
        f"{class_name:<12}: "
        f"{auc_value:.4f}"
    )


# ============================================================
# AVERAGE PRECISION
# ============================================================

print()
print("=" * 70)
print("AVERAGE PRECISION")
print("=" * 70)


ap_values = {}


for i, class_name in enumerate(
    CLASS_NAMES
):

    binary_true = (
        y_true == i
    ).astype(int)


    ap = average_precision_score(
        binary_true,
        y_probability[:, i]
    )


    ap_values[class_name] = ap


    print(
        f"{class_name:<12}: "
        f"{ap:.4f}"
    )


# ============================================================
# ROC CURVE
# ============================================================

plt.figure(
    figsize=(8, 6)
)


for i, class_name in enumerate(
    CLASS_NAMES
):

    binary_true = (
        y_true == i
    ).astype(int)


    fpr, tpr, _ = roc_curve(
        binary_true,
        y_probability[:, i]
    )


    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=(
            f"{class_name} "
            f"(AUC={roc_auc_values[class_name]:.3f})"
        )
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
    "ResNet18 ROC Curve"
)


plt.legend()


plt.tight_layout()


plt.savefig(
    os.path.join(
        RESULT_DIR,
        "resnet18_roc_curve.png"
    ),
    dpi=300
)


plt.close()


# ============================================================
# PRECISION-RECALL CURVE
# ============================================================

plt.figure(
    figsize=(8, 6)
)


for i, class_name in enumerate(
    CLASS_NAMES
):

    binary_true = (
        y_true == i
    ).astype(int)


    precision_curve, recall_curve, _ = (
        precision_recall_curve(
            binary_true,
            y_probability[:, i]
        )
    )


    plt.plot(
        recall_curve,
        precision_curve,
        linewidth=2,
        label=(
            f"{class_name} "
            f"(AP={ap_values[class_name]:.3f})"
        )
    )


plt.xlabel(
    "Recall"
)


plt.ylabel(
    "Precision"
)


plt.title(
    "ResNet18 Precision-Recall Curve"
)


plt.legend()


plt.tight_layout()


plt.savefig(
    os.path.join(
        RESULT_DIR,
        "resnet18_precision_recall_curve.png"
    ),
    dpi=300
)


plt.close()


# ============================================================
# CONFUSION MATRIX FIGURE
# ============================================================

plt.figure(
    figsize=(7, 6)
)


plt.imshow(
    cm,
    interpolation="nearest",
    cmap="Blues"
)


plt.title(
    "ResNet18 Confusion Matrix"
)


plt.colorbar()


plt.xticks(
    range(len(CLASS_NAMES)),
    CLASS_NAMES
)


plt.yticks(
    range(len(CLASS_NAMES)),
    CLASS_NAMES
)


plt.xlabel(
    "Predicted Label"
)


plt.ylabel(
    "True Label"
)


for i in range(
    len(CLASS_NAMES)
):

    for j in range(
        len(CLASS_NAMES)
    ):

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
        RESULT_DIR,
        "resnet18_confusion_matrix.png"
    ),
    dpi=300
)


plt.close()


# ============================================================
# SAVE OVERALL METRICS
# ============================================================

metrics_df = pd.DataFrame(
    {
        "Accuracy": [accuracy],

        "Precision": [precision],

        "Recall": [recall],

        "F1": [f1],

        "Balanced Accuracy":
            [balanced_accuracy],

        "MCC": [mcc],

        "Cohen Kappa":
            [kappa]
    }
)


metrics_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "resnet18_metrics.csv"
    ),
    index=False
)


# ============================================================
# SAVE CLASS METRICS
# ============================================================

class_metrics_df = pd.DataFrame(
    {
        "Class": CLASS_NAMES,

        "Sensitivity":
            sensitivity,

        "Specificity":
            specificity,

        "ROC_AUC": [
            roc_auc_values[name]
            for name in CLASS_NAMES
        ],

        "Average_Precision": [
            ap_values[name]
            for name in CLASS_NAMES
        ]
    }
)


class_metrics_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "resnet18_class_metrics.csv"
    ),
    index=False
)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)


cm_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "resnet18_confusion_matrix.csv"
    )
)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "resnet18_classification_report.csv"
    )
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame(
    {
        "true_label": y_true,

        "predicted_label": y_pred,

        "probability_Healthy":
            y_probability[:, 0],

        "probability_Asthma":
            y_probability[:, 1],

        "probability_COPD":
            y_probability[:, 2]
    }
)


prediction_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "resnet18_predictions.csv"
    ),
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    {
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "Balanced Accuracy",
            "MCC",
            "Cohen Kappa"
        ],

        "ResNet18": [
            accuracy,
            precision,
            recall,
            f1,
            balanced_accuracy,
            mcc,
            kappa
        ]
    }
)


summary_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "resnet18_final_summary.csv"
    ),
    index=False
)


# ============================================================
# COMPLETION
# ============================================================

print()
print("=" * 70)
print("RESNET18 EVALUATION COMPLETED")
print("=" * 70)

print()
print("Results saved to:")

print(
    RESULT_DIR
)

print()
print(
    "Evaluation files generated successfully."
)