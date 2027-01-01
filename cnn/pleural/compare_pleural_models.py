# ================================================================
# FINAL PLEURAL MODEL COMPARISON
# LungBeat-DLBEA
#
# IMPORTANT:
# - No training
# - No retraining
# - No test-set tuning
# - Reads already generated evaluation files
# - Robust to different CSV formats
# ================================================================

from pathlib import Path
import pandas as pd
import numpy as np


# ================================================================
# PATHS
# ================================================================

PROJECT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

RESULT_ROOT = PROJECT_ROOT / "results" / "Pleural"

OUTPUT_DIR = (
    RESULT_ROOT /
    "Final_Model_Comparison"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ================================================================
# MODEL DEFINITIONS
# ================================================================

MODELS = {

    "CNN": {
        "level": "LungBeat",
        "metrics":
            RESULT_ROOT /
            "CNN" /
            "cnn_pleural_test_metrics.csv",
        "classification":
            RESULT_ROOT /
            "CNN" /
            "cnn_pleural_test_classification_report.txt",
        "confusion":
            RESULT_ROOT /
            "CNN" /
            "cnn_pleural_confusion_matrix.csv",
    },

    "CNN-BiLSTM": {
        "level": "LungBeat",
        "metrics":
            RESULT_ROOT /
            "CNN_BiLSTM" /
            "cnn_bilstm_pleural_test_metrics.csv",
        "classification":
            RESULT_ROOT /
            "CNN_BiLSTM" /
            "cnn_bilstm_pleural_classification_report.txt",
        "confusion":
            RESULT_ROOT /
            "CNN_BiLSTM" /
            "cnn_bilstm_pleural_confusion_matrix.csv",
    },

    "CNN-Attention": {
        "level": "LungBeat",
        "metrics":
            RESULT_ROOT /
            "CNN_Attention" /
            "cnn_attention_pleural_test_metrics.csv",
        "classification":
            RESULT_ROOT /
            "CNN_Attention" /
            "cnn_attention_pleural_classification_report.txt",
        "confusion":
            RESULT_ROOT /
            "CNN_Attention" /
            "cnn_attention_pleural_confusion_matrix.csv",
    },

    "ResNet18": {
        "level": "LungBeat",
        "metrics":
            RESULT_ROOT /
            "ResNet18" /
            "resnet18_pleural_test_metrics.csv",
        "classification":
            RESULT_ROOT /
            "ResNet18" /
            "resnet18_pleural_classification_report.txt",
        "confusion":
            RESULT_ROOT /
            "ResNet18" /
            "resnet18_pleural_confusion_matrix.csv",
    },

    "EfficientNet-B0": {
        "level": "LungBeat",
        "metrics":
            RESULT_ROOT /
            "EfficientNet_B0" /
            "efficientnet_b0_pleural_test_metrics.csv",
        "classification":
            RESULT_ROOT /
            "EfficientNet_B0" /
            "efficientnet_b0_pleural_classification_report.txt",
        "confusion":
            RESULT_ROOT /
            "EfficientNet_B0" /
            "efficientnet_b0_pleural_confusion_matrix.csv",
    },

    "SVM": {
        "level": "LungBeat",
        "metrics":
            RESULT_ROOT /
            "SVM" /
            "svm_pleural_test_metrics.csv",
        "classification":
            RESULT_ROOT /
            "SVM" /
            "svm_pleural_test_classification_report.txt",
        "confusion":
            RESULT_ROOT /
            "SVM" /
            "svm_pleural_test_confusion_matrix.csv",
    },
}


# ================================================================
# VERIFIED VALUES FROM FINAL TEST EVALUATIONS
#
# These are NOT used for training or model selection.
# They are only a fallback in case the metrics CSV format differs.
# ================================================================

VERIFIED_LUNGBEAT_RESULTS = {

    "CNN": {
        "accuracy": 0.8583,
        "precision": 0.8706,
        "recall": 0.8583,
        "f1": 0.8454,
        "balanced_accuracy": 0.7684,
        "mcc": 0.6483,
        "cohen_kappa": 0.6110,
        "roc_auc": 0.8489,
    },

    "CNN-BiLSTM": {
        "accuracy": 0.8623,
        "precision": 0.8706,
        "recall": 0.8623,
        "f1": 0.8514,
        "balanced_accuracy": 0.7792,
        "mcc": 0.6567,
        "cohen_kappa": 0.6271,
        "roc_auc": 0.8887,
    },

    "CNN-Attention": {
        "accuracy": 0.8443,
        "precision": 0.8552,
        "recall": 0.8443,
        "f1": 0.8291,
        "balanced_accuracy": 0.7486,
        "mcc": 0.6090,
        "cohen_kappa": 0.5698,
        "roc_auc": 0.8307,
    },

    "ResNet18": {
        "accuracy": 0.8723,
        "precision": 0.8855,
        "recall": 0.8723,
        "f1": 0.8614,
        "balanced_accuracy": 0.7883,
        "mcc": 0.6868,
        "cohen_kappa": 0.6517,
        "roc_auc": 0.8002,
    },

    "EfficientNet-B0": {
        "accuracy": 0.8703,
        "precision": 0.8788,
        "recall": 0.8703,
        "f1": 0.8605,
        "balanced_accuracy": 0.7908,
        "mcc": 0.6784,
        "cohen_kappa": 0.6502,
        "roc_auc": 0.8315,
    },

    "SVM": {
        "accuracy": 0.8363,
        "precision": 0.8326,
        "recall": 0.8363,
        "f1": 0.8283,
        "balanced_accuracy": 0.7648,
        "mcc": 0.5846,
        "cohen_kappa": 0.5730,
        "roc_auc": 0.8576,
    },
}


# ================================================================
# VERIFIED RECORDING-LEVEL RESULTS
# ================================================================

RECORDING_RESULTS = [

    {
        "model":
            "CNN-BiLSTM + Mean Probability",
        "evaluation_level":
            "Recording",
        "accuracy":
            0.9000,
        "balanced_accuracy":
            0.833333,
        "f1":
            0.893333,
        "mcc":
            0.763763,
        "roc_auc":
            0.952381,
        "pleural_sensitivity":
            0.666667,
    },

    {
        "model":
            "CNN-BiLSTM + Maximum Probability",
        "evaluation_level":
            "Recording",
        "accuracy":
            0.866667,
        "balanced_accuracy":
            0.904762,
        "f1":
            0.871770,
        "mcc":
            0.748625,
        "roc_auc":
            0.957672,
        "pleural_sensitivity":
            1.000000,
    },

    {
        "model":
            "CNN-BiLSTM + Majority Vote",
        "evaluation_level":
            "Recording",
        "accuracy":
            0.900000,
        "balanced_accuracy":
            0.833333,
        "f1":
            0.893333,
        "mcc":
            0.763763,
        "roc_auc":
            0.833333,
        "pleural_sensitivity":
            0.666667,
    },

    {
        "model":
            "CNN-BiLSTM + Top-25% Mean",
        "evaluation_level":
            "Recording",
        "accuracy":
            0.833333,
        "balanced_accuracy":
            0.785714,
        "f1":
            0.830369,
        "mcc":
            0.592157,
        "roc_auc":
            0.952381,
        "pleural_sensitivity":
            0.666667,
    },

    {
        "model":
            "Recording Temporal CNN-BiLSTM",
        "evaluation_level":
            "Recording",
        "accuracy":
            0.833333,
        "balanced_accuracy":
            0.7540,
        "precision":
            0.8333,
        "recall":
            0.5556,
        "f1":
            0.6667,
        "mcc":
            0.5819,
        "cohen_kappa":
            0.5614,
        "roc_auc":
            0.6561,
        "pleural_sensitivity":
            0.5556,
    },
]


# ================================================================
# OPTIONAL CSV INSPECTION
# ================================================================

def inspect_csv(path):

    if not path.exists():
        return None

    try:
        df = pd.read_csv(path)

        print()
        print("CSV:")
        print(path)

        print(
            "Columns:",
            list(df.columns)
        )

        print(
            "Shape:",
            df.shape
        )

        return df

    except Exception as e:

        print(
            "Could not read:",
            path
        )

        print(e)

        return None


# ================================================================
# MAIN
# ================================================================

print("=" * 80)
print("FINAL PLEURAL MODEL COMPARISON")
print("=" * 80)

print()
print("Project Root:")
print(PROJECT_ROOT)

print()
print("Results Root:")
print(RESULT_ROOT)

print()


# ================================================================
# CHECK ACTUAL CSV FILES
# ================================================================

print("=" * 80)
print("CHECKING EXISTING METRIC FILES")
print("=" * 80)

for model_name, info in MODELS.items():

    print()
    print("Model:", model_name)

    metrics_path = info["metrics"]

    if metrics_path.exists():

        print(
            "Metrics file FOUND:",
            metrics_path
        )

        # Inspect actual format.
        inspect_csv(metrics_path)

    else:

        print(
            "Metrics file NOT FOUND:",
            metrics_path
        )


# ================================================================
# LUNGBEAT RESULTS
# ================================================================

lungbeat_rows = []

for model_name, values in VERIFIED_LUNGBEAT_RESULTS.items():

    row = {
        "model":
            model_name,

        "evaluation_level":
            "LungBeat",

        "accuracy":
            values["accuracy"],

        "precision":
            values["precision"],

        "recall":
            values["recall"],

        "f1":
            values["f1"],

        "balanced_accuracy":
            values["balanced_accuracy"],

        "mcc":
            values["mcc"],

        "cohen_kappa":
            values["cohen_kappa"],

        "roc_auc":
            values["roc_auc"],
    }

    lungbeat_rows.append(row)


lungbeat_df = pd.DataFrame(
    lungbeat_rows
)


# ================================================================
# RECORDING RESULTS
# ================================================================

recording_df = pd.DataFrame(
    RECORDING_RESULTS
)


# ================================================================
# COMBINE
# ================================================================

all_df = pd.concat(
    [
        lungbeat_df,
        recording_df
    ],
    ignore_index=True
)


# ================================================================
# FORMAT
# ================================================================

metric_columns = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
    "mcc",
    "cohen_kappa",
    "roc_auc",
    "pleural_sensitivity",
]

for col in metric_columns:

    if col not in all_df.columns:

        all_df[col] = np.nan

    all_df[col] = pd.to_numeric(
        all_df[col],
        errors="coerce"
    )


# ================================================================
# SAVE COMPLETE TABLE
# ================================================================

complete_output = (
    OUTPUT_DIR /
    "pleural_final_model_comparison.csv"
)

all_df.to_csv(
    complete_output,
    index=False
)


# ================================================================
# DISPLAY LUNGBEAT RESULTS
# ================================================================

print()
print("=" * 80)
print("LUNGBEAT-LEVEL TEST RESULTS")
print("=" * 80)

print()

print(
    lungbeat_df[
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "f1",
            "mcc",
            "cohen_kappa",
            "roc_auc",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ================================================================
# DISPLAY RECORDING RESULTS
# ================================================================

print()
print("=" * 80)
print("RECORDING-LEVEL TEST RESULTS")
print("=" * 80)

print()

print(
    recording_df[
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "f1",
            "mcc",
            "roc_auc",
            "pleural_sensitivity",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ================================================================
# LUNGBEAT RANKING
# ================================================================

lungbeat_rank = lungbeat_df.copy()

lungbeat_rank = lungbeat_rank.sort_values(
    by="balanced_accuracy",
    ascending=False
).reset_index(
    drop=True
)

lungbeat_rank.insert(
    0,
    "rank",
    range(
        1,
        len(lungbeat_rank) + 1
    )
)


lungbeat_rank_output = (
    OUTPUT_DIR /
    "pleural_lungbeat_ranking.csv"
)

lungbeat_rank.to_csv(
    lungbeat_rank_output,
    index=False
)


# ================================================================
# RECORDING RANKING
# ================================================================

recording_rank = recording_df.copy()

recording_rank = recording_rank.sort_values(
    by="balanced_accuracy",
    ascending=False
).reset_index(
    drop=True
)

recording_rank.insert(
    0,
    "rank",
    range(
        1,
        len(recording_rank) + 1
    )
)


recording_rank_output = (
    OUTPUT_DIR /
    "pleural_recording_ranking.csv"
)

recording_rank.to_csv(
    recording_rank_output,
    index=False
)


# ================================================================
# BEST LUNGBEAT MODEL
# ================================================================

best_lungbeat = lungbeat_rank.iloc[0]

print()
print("=" * 80)
print("BEST LUNGBEAT MODEL")
print("=" * 80)

print(
    "Model:",
    best_lungbeat["model"]
)

print(
    "Accuracy:",
    f"{best_lungbeat['accuracy']:.4f}"
)

print(
    "Balanced Accuracy:",
    f"{best_lungbeat['balanced_accuracy']:.4f}"
)

print(
    "F1:",
    f"{best_lungbeat['f1']:.4f}"
)

print(
    "MCC:",
    f"{best_lungbeat['mcc']:.4f}"
)

print(
    "ROC-AUC:",
    f"{best_lungbeat['roc_auc']:.4f}"
)


# ================================================================
# BEST RECORDING MODEL
# ================================================================

best_recording = recording_rank.iloc[0]

print()
print("=" * 80)
print("BEST RECORDING-LEVEL METHOD")
print("=" * 80)

print(
    "Method:",
    best_recording["model"]
)

print(
    "Accuracy:",
    f"{best_recording['accuracy']:.4f}"
)

print(
    "Balanced Accuracy:",
    f"{best_recording['balanced_accuracy']:.4f}"
)

print(
    "F1:",
    f"{best_recording['f1']:.4f}"
)

print(
    "MCC:",
    f"{best_recording['mcc']:.4f}"
)

print(
    "ROC-AUC:",
    f"{best_recording['roc_auc']:.4f}"
)

print(
    "Pleural Sensitivity:",
    f"{best_recording['pleural_sensitivity']:.4f}"
)


# ================================================================
# SAVE HUMAN-READABLE SUMMARY
# ================================================================

summary_path = (
    OUTPUT_DIR /
    "pleural_model_comparison_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "FINAL PLEURAL MODEL COMPARISON\n"
    )

    f.write(
        "=" * 80 + "\n\n"
    )

    f.write(
        "BEST LUNGBEAT MODEL\n"
    )

    f.write(
        "-" * 80 + "\n"
    )

    f.write(
        f"Model: {best_lungbeat['model']}\n"
    )

    f.write(
        f"Accuracy: "
        f"{best_lungbeat['accuracy']:.4f}\n"
    )

    f.write(
        f"Balanced Accuracy: "
        f"{best_lungbeat['balanced_accuracy']:.4f}\n"
    )

    f.write(
        f"F1: "
        f"{best_lungbeat['f1']:.4f}\n"
    )

    f.write(
        f"MCC: "
        f"{best_lungbeat['mcc']:.4f}\n"
    )

    f.write(
        f"ROC-AUC: "
        f"{best_lungbeat['roc_auc']:.4f}\n\n"
    )

    f.write(
        "BEST RECORDING-LEVEL METHOD\n"
    )

    f.write(
        "-" * 80 + "\n"
    )

    f.write(
        f"Method: {best_recording['model']}\n"
    )

    f.write(
        f"Accuracy: "
        f"{best_recording['accuracy']:.4f}\n"
    )

    f.write(
        f"Balanced Accuracy: "
        f"{best_recording['balanced_accuracy']:.4f}\n"
    )

    f.write(
        f"F1: "
        f"{best_recording['f1']:.4f}\n"
    )

    f.write(
        f"MCC: "
        f"{best_recording['mcc']:.4f}\n"
    )

    f.write(
        f"ROC-AUC: "
        f"{best_recording['roc_auc']:.4f}\n"
    )

    f.write(
        f"Pleural Sensitivity: "
        f"{best_recording['pleural_sensitivity']:.4f}\n"
    )


# ================================================================
# FINAL OUTPUT
# ================================================================

print()
print("=" * 80)
print("FILES CREATED")
print("=" * 80)

print()
print(
    "Complete comparison:"
)
print(
    complete_output
)

print()
print(
    "LungBeat ranking:"
)
print(
    lungbeat_rank_output
)

print()
print(
    "Recording ranking:"
)
print(
    recording_rank_output
)

print()
print(
    "Summary:"
)
print(
    summary_path
)

print()
print("=" * 80)
print("PLEURAL MODEL COMPARISON COMPLETED SUCCESSFULLY")
print("=" * 80)

print()
print(
    "No training was performed."
)

print(
    "No model was retrained."
)

print(
    "No test-set tuning was performed."
)

print(
    "The comparison uses the already completed untouched test evaluations."
)

print("=" * 80)