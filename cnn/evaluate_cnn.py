"""
============================================================
CNN BASELINE EVALUATION

LungBeat Evaluation Framework

Author : Supriya Rao
============================================================
"""

import sys
from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)

# ============================================================
# IMPORTS
# ============================================================

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader

# ============================================================
# CNN MODEL
# ============================================================

from model import CNNBaseline

# ============================================================
# DATASET
# ============================================================

from dlbea.dataset import DLBEADataset

# ============================================================
# CONFIGURATION
# ============================================================

from dlbea_config import (
    TEST_CSV,
    FEATURE_ROOT,
    MODEL_DIR,
    RESULTS_DIR,
    BATCH_SIZE,
    NUM_CLASSES
)

# ============================================================
# METRICS
# ============================================================

from utils.metrics import (
    compute_metrics,
    get_confusion_matrix,
    get_classification_report,
    sensitivity_specificity
)

# ============================================================
# PLOTS
# ============================================================

from utils.plots import (
    plot_confusion,
    plot_normalized_confusion,
    plot_roc_curve,
    plot_precision_recall_curve
)

# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 70)
print("LUNGBEAT CNN BASELINE EVALUATION")
print("=" * 70)

print()
print("Device :", DEVICE)

# ============================================================
# DIRECTORIES
# ============================================================

MODEL_DIR = Path(MODEL_DIR)

RESULTS_DIR = Path(RESULTS_DIR)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# CNN CHECKPOINT
# ============================================================

BEST_MODEL_PATH = (
    MODEL_DIR /
    "best_cnn.pth"
)

print()
print("Model Checkpoint :")
print(BEST_MODEL_PATH)

print()
print(
    "Checkpoint Exists :",
    BEST_MODEL_PATH.exists()
)

if not BEST_MODEL_PATH.exists():

    raise FileNotFoundError(
        f"CNN checkpoint not found:\n"
        f"{BEST_MODEL_PATH}"
    )
# ============================================================
# LOAD TEST DATASET
# ============================================================

print()
print("=" * 70)
print("LOADING TEST DATASET")
print("=" * 70)

test_dataset = DLBEADataset(

    csv_file=TEST_CSV,

    feature_root=FEATURE_ROOT,

    train=False

)

print()
print("Testing Samples :", len(test_dataset))

# ============================================================
# TEST DATALOADER
# ============================================================

test_loader = DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0,

    pin_memory=torch.cuda.is_available()

)

print()
print("Testing Batches :", len(test_loader))
# ============================================================
# LOAD BEST CNN MODEL
# ============================================================

print()
print("=" * 70)
print("LOADING BEST CNN MODEL")
print("=" * 70)

model = CNNBaseline(
    num_classes=NUM_CLASSES
).to(DEVICE)

checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=DEVICE
)

# ------------------------------------------------------------
# Load checkpoint
# ------------------------------------------------------------

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(
        checkpoint
    )

model.eval()

print()
print("Model Loaded Successfully")

# ============================================================
# INFERENCE
# ============================================================

print()
print("=" * 70)
print("RUNNING CNN INFERENCE")
print("=" * 70)

all_targets = []
all_predictions = []
all_probabilities = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        # Forward pass
        outputs = model(images)

        # Class probabilities
        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        # Predicted class
        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        # Store results
        all_targets.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

# ============================================================
# CONVERT TO NUMPY
# ============================================================

y_true = np.asarray(
    all_targets
)

y_pred = np.asarray(
    all_predictions
)

y_score = np.asarray(
    all_probabilities
)

print()
print("Inference Completed Successfully")

print()
print("Prediction Shape :", y_pred.shape)

print(
    "Probability Shape :",
    y_score.shape
)

print(
    "Target Shape     :",
    y_true.shape
)
# ============================================================
# COMPUTE OVERALL METRICS
# ============================================================

print()
print("=" * 70)
print("COMPUTING CNN METRICS")
print("=" * 70)

metrics = compute_metrics(
    y_true,
    y_pred
)

# ============================================================
# DISPLAY OVERALL METRICS
# ============================================================

print()

print(
    f"Accuracy                 : "
    f"{metrics['Accuracy']:.4f}"
)

print(
    f"Precision                : "
    f"{metrics['Precision']:.4f}"
)

print(
    f"Recall                   : "
    f"{metrics['Recall']:.4f}"
)

print(
    f"F1                       : "
    f"{metrics['F1']:.4f}"
)

print(
    f"Balanced Accuracy        : "
    f"{metrics['Balanced Accuracy']:.4f}"
)

print(
    f"MCC                      : "
    f"{metrics['MCC']:.4f}"
)

print(
    f"Cohen Kappa              : "
    f"{metrics['Cohen Kappa']:.4f}"
)

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = get_confusion_matrix(
    y_true,
    y_pred
)

print()
print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print()
print(cm)

# ============================================================
# SENSITIVITY & SPECIFICITY
# ============================================================

sensitivity, specificity = sensitivity_specificity(
    cm
)

class_names = [
    "Healthy",
    "Asthma",
    "COPD"
]

print()
print("Sensitivity")

for name, value in zip(
    class_names,
    sensitivity
):

    print(
        f"{name:<12}: {value:.4f}"
    )

print()
print("Specificity")

for name, value in zip(
    class_names,
    specificity
):

    print(
        f"{name:<12}: {value:.4f}"
    )
    # ============================================================
# CLASSIFICATION REPORT
# ============================================================

print()
print("=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

classification_report_dict = get_classification_report(
    y_true,
    y_pred,
    class_names
)

classification_report_df = pd.DataFrame(
    classification_report_dict
).transpose()

print()
print(classification_report_df)

# ============================================================
# SAVE OVERALL METRICS
# ============================================================

metrics_df = pd.DataFrame(
    [metrics]
)

metrics_path = (
    RESULTS_DIR /
    "cnn_metrics.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)

# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_path = (
    RESULTS_DIR /
    "cnn_classification_report.csv"
)

classification_report_df.to_csv(
    report_path
)

# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)

cm_path = (
    RESULTS_DIR /
    "cnn_confusion_matrix.csv"
)

cm_df.to_csv(
    cm_path
)

# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({

    "true_label": y_true,

    "predicted_label": y_pred

})

# ------------------------------------------------------------
# Add probability columns
# ------------------------------------------------------------

for i, class_name in enumerate(class_names):

    prediction_df[
        f"probability_{class_name}"
    ] = y_score[:, i]

prediction_path = (
    RESULTS_DIR /
    "cnn_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)

# ============================================================
# SAVE SENSITIVITY & SPECIFICITY
# ============================================================

class_metrics_df = pd.DataFrame({

    "Class": class_names,

    "Sensitivity": sensitivity,

    "Specificity": specificity

})

class_metrics_path = (
    RESULTS_DIR /
    "cnn_class_metrics.csv"
)

class_metrics_df.to_csv(
    class_metrics_path,
    index=False
)

# ============================================================
# DISPLAY SAVED FILES
# ============================================================

print()
print("=" * 70)
print("CNN RESULTS SAVED")
print("=" * 70)

print()
print("Overall Metrics       :", metrics_path)

print("Classification Report :", report_path)

print("Confusion Matrix      :", cm_path)

print("Predictions           :", prediction_path)

print("Class Metrics         :", class_metrics_path)
# ============================================================
# CONFUSION MATRIX PLOTS
# ============================================================

print()
print("=" * 70)
print("GENERATING CONFUSION MATRICES")
print("=" * 70)

# ------------------------------------------------------------
# Standard Confusion Matrix
# ------------------------------------------------------------

plot_confusion(
    y_true,
    y_pred,
    class_names,
    RESULTS_DIR
)

print()
print("Confusion Matrix Saved")

# ------------------------------------------------------------
# Normalized Confusion Matrix
# ------------------------------------------------------------

plot_normalized_confusion(
    y_true,
    y_pred,
    class_names,
    RESULTS_DIR
)

print(
    "Normalized Confusion Matrix Saved"
)
# ============================================================
# ROC CURVE
# ============================================================

print()
print("=" * 70)
print("GENERATING ROC CURVE")
print("=" * 70)

roc_scores = plot_roc_curve(
    y_true,
    y_score,
    class_names,
    RESULTS_DIR
)

print()
print("ROC Curve Saved")

print()

for class_name, score in roc_scores.items():

    print(
        f"{class_name:<12}: "
        f"{score:.4f}"
    )

# ============================================================
# PRECISION-RECALL CURVE
# ============================================================

print()
print("=" * 70)
print("GENERATING PRECISION-RECALL CURVE")
print("=" * 70)

plot_precision_recall_curve(
    y_true,
    y_score,
    class_names,
    RESULTS_DIR
)

print()
print("Precision-Recall Curve Saved")
# ============================================================
# FINAL CNN EVALUATION SUMMARY
# ============================================================

print()
print("=" * 70)
print("CNN BASELINE FINAL EVALUATION")
print("=" * 70)

print()

print(f"Accuracy              : {metrics['Accuracy']:.4f}")
print(f"Precision             : {metrics['Precision']:.4f}")
print(f"Recall                : {metrics['Recall']:.4f}")
print(f"F1 Score              : {metrics['F1']:.4f}")
print(f"Balanced Accuracy     : {metrics['Balanced Accuracy']:.4f}")
print(f"MCC                   : {metrics['MCC']:.4f}")
print(f"Cohen Kappa           : {metrics['Cohen Kappa']:.4f}")

print()

print("Sensitivity")

for name, value in zip(
    class_names,
    sensitivity
):

    print(
        f"{name:<12}: {value:.4f}"
    )

print()

print("Specificity")

for name, value in zip(
    class_names,
    specificity
):

    print(
        f"{name:<12}: {value:.4f}"
    )

# ============================================================
# SAVE FINAL SUMMARY
# ============================================================

summary_df = pd.DataFrame({

    "Metric": [

        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Balanced Accuracy",
        "MCC",
        "Cohen Kappa"

    ],

    "CNN": [

        metrics["Accuracy"],
        metrics["Precision"],
        metrics["Recall"],
        metrics["F1"],
        metrics["Balanced Accuracy"],
        metrics["MCC"],
        metrics["Cohen Kappa"]

    ]

})

summary_path = (
    RESULTS_DIR /
    "cnn_final_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

# ============================================================
# FINAL MESSAGE
# ============================================================

print()
print("=" * 70)

print(
    "CNN BASELINE EVALUATION COMPLETED SUCCESSFULLY"
)

print("=" * 70)

print()

print("Results Directory :")

print(RESULTS_DIR)

print()

print("Final Summary :")

print(summary_path)

print()

print("=" * 70)