"""
============================================================
Plots Utility
DLBEA Evaluation Framework

Author : Supriya Rao
============================================================
"""

import os
import numpy as np
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)

from sklearn.preprocessing import label_binarize

import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix
)


# ==========================================================
# Create Result Folder
# ==========================================================

def create_result_folder(folder="results"):

    os.makedirs(folder, exist_ok=True)


# ==========================================================
# Training History
# ==========================================================

def plot_training_history(

        history_csv,

        save_folder="results"

):

    create_result_folder(save_folder)

    history = pd.read_csv(history_csv)

    # ---------------- Accuracy ----------------

    plt.figure(figsize=(8,6))

    plt.plot(

        history["epoch"],

        history["train_accuracy"],

        linewidth=3,

        label="Training"

    )

    plt.plot(

        history["epoch"],

        history["validation_accuracy"],

        linewidth=3,

        label="Validation"

    )

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy (%)")

    plt.title("Training and Validation Accuracy")

    plt.grid(alpha=0.3)

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        os.path.join(

            save_folder,

            "accuracy_curve.png"

        ),

        dpi=300

    )

    plt.close()

    # ---------------- Loss ----------------

    plt.figure(figsize=(8,6))

    plt.plot(

        history["epoch"],

        history["train_loss"],

        linewidth=3,

        label="Training"

    )

    plt.plot(

        history["epoch"],

        history["validation_loss"],

        linewidth=3,

        label="Validation"

    )

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.title("Training and Validation Loss")

    plt.grid(alpha=0.3)

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        os.path.join(

            save_folder,

            "loss_curve.png"

        ),

        dpi=300

    )

    plt.close()


# ==========================================================
# Confusion Matrix
# ==========================================================

def plot_confusion(

        y_true,

        y_pred,

        labels,

        save_folder="results"

):

    create_result_folder(save_folder)

    cm = confusion_matrix(

        y_true,

        y_pred

    )

    fig, ax = plt.subplots(

        figsize=(7,6)

    )

    disp = ConfusionMatrixDisplay(

        confusion_matrix=cm,

        display_labels=labels

    )

    disp.plot(

        cmap="Blues",

        ax=ax,

        colorbar=True,

        values_format="d"

    )

    plt.tight_layout()

    plt.savefig(

        os.path.join(

            save_folder,

            "confusion_matrix.png"

        ),

        dpi=300

    )

    plt.close()


# ==========================================================
# Normalized Confusion Matrix
# ==========================================================

def plot_normalized_confusion(

        y_true,

        y_pred,

        labels,

        save_folder="results"

):

    create_result_folder(save_folder)

    cm = confusion_matrix(

        y_true,

        y_pred,

        normalize="true"

    )

    fig, ax = plt.subplots(

        figsize=(7,6)

    )

    disp = ConfusionMatrixDisplay(

        confusion_matrix=cm,

        display_labels=labels

    )

    disp.plot(

        cmap="Blues",

        ax=ax,

        values_format=".2f",

        colorbar=True

    )

    plt.tight_layout()

    plt.savefig(

        os.path.join(

            save_folder,

            "confusion_matrix_normalized.png"

        ),

        dpi=300

    )

    plt.close()
    # ==========================================================
# ROC CURVE
# ==========================================================

def plot_roc_curve(

    y_true,

    y_score,

    class_names,

    save_folder

):

    n_classes = len(class_names)

    y_true_bin = label_binarize(

        y_true,

        classes=np.arange(n_classes)

    )

    plt.figure(figsize=(8, 6))

    roc_scores = {}

    for i in range(n_classes):

        fpr, tpr, _ = roc_curve(

            y_true_bin[:, i],

            y_score[:, i]

        )

        roc_auc = auc(fpr, tpr)

        roc_scores[class_names[i]] = roc_auc

        plt.plot(

            fpr,

            tpr,

            linewidth=2,

            label=f"{class_names[i]} (AUC={roc_auc:.3f})"

        )

    plt.plot(

        [0, 1],

        [0, 1],

        linestyle="--"

    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve")

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        save_folder / "roc_curve.png",

        dpi=300

    )

    plt.close()

    return roc_scores
# ==========================================================
# PRECISION-RECALL CURVE
# ==========================================================

def plot_precision_recall_curve(

    y_true,

    y_score,

    class_names,

    save_folder

):

    n_classes = len(class_names)

    y_true_bin = label_binarize(

        y_true,

        classes=np.arange(n_classes)

    )

    plt.figure(figsize=(8, 6))

    for i in range(n_classes):

        precision, recall, _ = precision_recall_curve(

            y_true_bin[:, i],

            y_score[:, i]

        )

        ap = average_precision_score(

            y_true_bin[:, i],

            y_score[:, i]

        )

        plt.plot(

            recall,

            precision,

            linewidth=2,

            label=f"{class_names[i]} (AP={ap:.3f})"

        )

    plt.xlabel("Recall")

    plt.ylabel("Precision")

    plt.title("Precision-Recall Curve")

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        save_folder / "precision_recall_curve.png",

        dpi=300

    )

    plt.close()