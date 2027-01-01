"""
============================================================
Helper Functions
DLBEA Evaluation Framework

Author : Supriya Rao
============================================================
"""

from pathlib import Path
import pandas as pd


# ==========================================================
# Create Results Folder
# ==========================================================

def create_results_folder(results_dir="results"):

    results_path = Path(results_dir)

    results_path.mkdir(
        parents=True,
        exist_ok=True
    )

    return results_path


# ==========================================================
# Save Predictions
# ==========================================================

def save_predictions(
    y_true,
    y_pred,
    class_names,
    save_path
):

    df = pd.DataFrame({

        "True_Label": [
            class_names[i] for i in y_true
        ],

        "Predicted_Label": [
            class_names[i] for i in y_pred
        ]

    })

    df.to_csv(
        save_path,
        index=False
    )


# ==========================================================
# Save Metrics
# ==========================================================

def save_metrics(
    metrics,
    save_path
):

    with open(save_path, "w") as f:

        f.write("=" * 60 + "\n")
        f.write("DLBEA Evaluation Metrics\n")
        f.write("=" * 60 + "\n\n")

        for key, value in metrics.items():

            if isinstance(value, float):

                f.write(f"{key:<25}: {value:.4f}\n")

            else:

                f.write(f"{key:<25}: {value}\n")


# ==========================================================
# Save Classification Report
# ==========================================================

def save_classification_report(
    report,
    save_path
):

    df = pd.DataFrame(report).transpose()

    df.to_csv(save_path)


# ==========================================================
# Save Evaluation Summary
# ==========================================================

def save_summary(
    metrics,
    save_path
):

    with open(save_path, "w") as f:

        f.write("=" * 60 + "\n")
        f.write("Evaluation Summary\n")
        f.write("=" * 60 + "\n\n")

        f.write(
            f"Accuracy            : {metrics['Accuracy']:.4f}\n"
        )

        f.write(
            f"Precision          : {metrics['Precision']:.4f}\n"
        )

        f.write(
            f"Recall             : {metrics['Recall']:.4f}\n"
        )

        f.write(
            f"F1 Score           : {metrics['F1']:.4f}\n"
        )

        f.write(
            f"Balanced Accuracy  : {metrics['Balanced Accuracy']:.4f}\n"
        )

        f.write(
            f"MCC                : {metrics['MCC']:.4f}\n"
        )

        f.write(
            f"Cohen Kappa        : {metrics['Cohen Kappa']:.4f}\n"


        )


# ==========================================================
# Save ROC-AUC Scores
# ==========================================================

def save_roc_auc(
    roc_scores,
    save_path
):

    df = pd.DataFrame(

        roc_scores.items(),

        columns=[
            "Class",
            "ROC_AUC"
        ]

    )

    df.to_csv(
        save_path,
        index=False
    )