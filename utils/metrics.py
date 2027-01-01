"""
============================================================
Metrics Utility
DLBEA Evaluation Framework

Author : Supriya Rao
============================================================
"""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    cohen_kappa_score,
    confusion_matrix,
    classification_report
)


# ==========================================================
# Overall Metrics
# ==========================================================

def compute_metrics(y_true, y_pred):

    metrics = {

        "Accuracy":
            accuracy_score(y_true, y_pred),

        "Precision":
            precision_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            ),

        "Recall":
            recall_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            ),

        "F1":
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            ),

        "Balanced Accuracy":
            balanced_accuracy_score(
                y_true,
                y_pred
            ),

        "MCC":
            matthews_corrcoef(
                y_true,
                y_pred
            ),

        "Cohen Kappa":
            cohen_kappa_score(
                y_true,
                y_pred
            )

    }

    return metrics


# ==========================================================
# Confusion Matrix
# ==========================================================

def get_confusion_matrix(y_true, y_pred):

    return confusion_matrix(
        y_true,
        y_pred
    )


# ==========================================================
# Classification Report
# ==========================================================

def get_classification_report(
        y_true,
        y_pred,
        target_names):

    return classification_report(

        y_true,

        y_pred,

        target_names=target_names,

        output_dict=True,

        zero_division=0

    )


# ==========================================================
# Sensitivity & Specificity
# ==========================================================

def sensitivity_specificity(cm):

    sensitivity = []

    specificity = []

    for i in range(len(cm)):

        tp = cm[i, i]

        fn = np.sum(cm[i, :]) - tp

        fp = np.sum(cm[:, i]) - tp

        tn = np.sum(cm) - tp - fn - fp

        sen = tp / (tp + fn + 1e-10)

        spe = tn / (tn + fp + 1e-10)

        sensitivity.append(sen)

        specificity.append(spe)

    return sensitivity, specificity