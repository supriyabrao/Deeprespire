"""
============================================================
LUNGBEAT-DLBEA
SVM BASELINE
============================================================

Author : Supriya Rao

Purpose:
Classical SVM baseline using the SAME dataset split
and Log-Mel features used by the DLBEA/CNN experiments.

Classes:
    Healthy
    Asthma
    COPD

============================================================
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_ROOT / "datasets"

FEATURE_ROOT = DATASET_ROOT / "logmel"

TRAIN_CSV = DATASET_ROOT / "train.csv"
VALIDATION_CSV = DATASET_ROOT / "validation.csv"
TEST_CSV = DATASET_ROOT / "test.csv"

RESULTS_DIR = PROJECT_ROOT / "results" / "SVM"

RESULTS_DIR.mkdir(
    parents=True,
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

RANDOM_STATE = 42


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 70)
print("LUNGBEAT-DLBEA")
print("SVM BASELINE")
print("=" * 70)

print()
print("Project Root :", PROJECT_ROOT)
print("Dataset Root :", DATASET_ROOT)
print("Feature Root :", FEATURE_ROOT)
print("Results      :", RESULTS_DIR)


# ============================================================
# VERIFY FILES
# ============================================================

print()
print("=" * 70)
print("VERIFYING DATASET FILES")
print("=" * 70)

required_files = [
    TRAIN_CSV,
    VALIDATION_CSV,
    TEST_CSV
]

for file_path in required_files:

    print()
    print(file_path)

    if file_path.exists():

        print("Exists : YES")

    else:

        print("Exists : NO")

        raise FileNotFoundError(
            f"Required dataset file not found:\n{file_path}"
        )


# ============================================================
# LOAD CSV FILES
# ============================================================

print()
print("=" * 70)
print("LOADING DATASETS")
print("=" * 70)

train_df = pd.read_csv(
    TRAIN_CSV
)

validation_df = pd.read_csv(
    VALIDATION_CSV
)

test_df = pd.read_csv(
    TEST_CSV
)

print()
print(
    "Training Samples   :",
    len(train_df)
)

print(
    "Validation Samples :",
    len(validation_df)
)

print(
    "Testing Samples    :",
    len(test_df)
)


# ============================================================
# VERIFY COLUMNS
# ============================================================

print()
print("Training Columns:")

print(
    train_df.columns.tolist()
)


required_columns = [
    "feature_path",
    "label"
]

for column in required_columns:

    if column not in train_df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )


# ============================================================
# DISPLAY LABEL DISTRIBUTION
# ============================================================

print()
print("=" * 70)
print("LABEL DISTRIBUTION")
print("=" * 70)

print()
print("Training:")
print(
    train_df["label"].value_counts()
)

print()
print("Validation:")
print(
    validation_df["label"].value_counts()
)

print()
print("Testing:")
print(
    test_df["label"].value_counts()
)


# ============================================================
# VERIFY TEST SET
# ============================================================

print()
print("=" * 70)
print("VERIFYING TEST SET")
print("=" * 70)

print()
print(
    "Expected Test Samples : 128"
)

print(
    "Actual Test Samples   :",
    len(test_df)
)

if len(test_df) != 128:

    raise ValueError(
        "STOP: Test set is not the same 128-sample "
        "test set used by DLBEA/CNN."
    )

print()
print("Test class counts:")

test_counts = (
    test_df["label"]
    .value_counts()
    .reindex(CLASS_NAMES, fill_value=0)
)

print(test_counts)

expected_counts = {
    "Healthy": 12,
    "Asthma": 37,
    "COPD": 79
}

for class_name in CLASS_NAMES:

    actual = int(
        test_counts[class_name]
    )

    expected = expected_counts[class_name]

    if actual != expected:

        raise ValueError(
            f"STOP: {class_name} test count is "
            f"{actual}, expected {expected}."
        )

print()
print("TEST SET VERIFIED SUCCESSFULLY")


# ============================================================
# FEATURE PATH RESOLUTION
# ============================================================

def resolve_feature_path(relative_path):

    relative_path = str(
        relative_path
    ).replace(
        "\\",
        os.sep
    )

    path = Path(relative_path)

    # --------------------------------------------------------
    # If absolute path
    # --------------------------------------------------------

    if path.is_absolute():

        if path.exists():

            return path

    # --------------------------------------------------------
    # Main location:
    # datasets/logmel/COPD/...
    # --------------------------------------------------------

    candidate = (
        FEATURE_ROOT /
        path
    )

    if candidate.exists():

        return candidate

    # --------------------------------------------------------
    # Alternative:
    # project_root/datasets/logmel/...
    # --------------------------------------------------------

    candidate = (
        PROJECT_ROOT /
        "datasets" /
        "logmel" /
        path
    )

    if candidate.exists():

        return candidate

    # --------------------------------------------------------
    # Failure
    # --------------------------------------------------------

    raise FileNotFoundError(
        "\nFeature file not found.\n"
        f"CSV path : {relative_path}\n"
        f"Checked : {FEATURE_ROOT / path}\n"
    )


# ============================================================
# LOAD LOG-MEL FEATURES
# ============================================================

def load_features(df):

    X = []
    y = []

    for index, row in df.iterrows():

        feature_path = resolve_feature_path(
            row["feature_path"]
        )

        feature = np.load(
            feature_path
        )

        # ----------------------------------------------------
        # Verify feature dimensions
        # ----------------------------------------------------

        if feature.ndim != 2:

            raise ValueError(
                f"Unexpected feature shape "
                f"{feature.shape} at "
                f"{feature_path}"
            )

        # ----------------------------------------------------
        # Expected Log-Mel shape
        # ----------------------------------------------------

        if feature.shape != (128, 128):

            raise ValueError(
                f"Unexpected Log-Mel shape "
                f"{feature.shape} at "
                f"{feature_path}. "
                f"Expected (128, 128)."
            )

        # ----------------------------------------------------
        # Flatten for SVM
        # ----------------------------------------------------

        feature_vector = feature.reshape(
            -1
        )

        X.append(
            feature_vector
        )

        label = row["label"]

        if label not in LABEL_MAP:

            raise ValueError(
                f"Unknown label: {label}"
            )

        y.append(
            LABEL_MAP[label]
        )

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(
        y,
        dtype=np.int64
    )

    return X, y


# ============================================================
# LOAD TRAINING FEATURES
# ============================================================

print()
print("=" * 70)
print("LOADING TRAINING FEATURES")
print("=" * 70)

X_train, y_train = load_features(
    train_df
)

print()
print(
    "Training Matrix :",
    X_train.shape
)

print(
    "Training Labels :",
    y_train.shape
)


# ============================================================
# LOAD VALIDATION FEATURES
# ============================================================

print()
print("=" * 70)
print("LOADING VALIDATION FEATURES")
print("=" * 70)

X_validation, y_validation = load_features(
    validation_df
)

print()
print(
    "Validation Matrix :",
    X_validation.shape
)

print(
    "Validation Labels :",
    y_validation.shape
)


# ============================================================
# LOAD TEST FEATURES
# ============================================================

print()
print("=" * 70)
print("LOADING TEST FEATURES")
print("=" * 70)

X_test, y_test = load_features(
    test_df
)

print()
print(
    "Test Matrix :",
    X_test.shape
)

print(
    "Test Labels :",
    y_test.shape
)


# ============================================================
# FEATURE INFORMATION
# ============================================================

print()
print("=" * 70)
print("FEATURE INFORMATION")
print("=" * 70)

print()
print("Original Log-Mel Shape : (128, 128)")

print(
    "Flattened Feature Size :",
    X_train.shape[1]
)

print(
    "Expected Feature Size  :",
    128 * 128
)


# ============================================================
# BUILD SVM
# ============================================================

print()
print("=" * 70)
print("BUILDING SVM")
print("=" * 70)

svm_model = Pipeline(
    steps=[

        (
            "scaler",
            StandardScaler()
        ),

        (
            "svm",
            SVC(
                kernel="rbf",
                C=10.0,
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=RANDOM_STATE
            )
        )
    ]
)


print()
print("Kernel       : RBF")
print("C            : 10.0")
print("Gamma        : scale")
print("Class Weight : balanced")
print("Probability  : enabled")


# ============================================================
# TRAIN SVM
# ============================================================

print()
print("=" * 70)
print("TRAINING SVM")
print("=" * 70)

svm_model.fit(
    X_train,
    y_train
)

print()
print("SVM Training Completed Successfully")


# ============================================================
# VALIDATION
# ============================================================

print()
print("=" * 70)
print("VALIDATION")
print("=" * 70)

validation_predictions = svm_model.predict(
    X_validation
)

validation_accuracy = accuracy_score(
    y_validation,
    validation_predictions
)

print()
print(
    "Validation Accuracy :",
    f"{validation_accuracy:.4f}"
)


# ============================================================
# TEST PREDICTION
# ============================================================

print()
print("=" * 70)
print("TEST INFERENCE")
print("=" * 70)

y_pred = svm_model.predict(
    X_test
)

y_probability = svm_model.predict_proba(
    X_test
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


# ============================================================
# METRICS
# ============================================================

print()
print("=" * 70)
print("SVM TEST RESULTS")
print("=" * 70)

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    y_pred
)

mcc = matthews_corrcoef(
    y_test,
    y_pred
)

kappa = cohen_kappa_score(
    y_test,
    y_pred
)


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
    y_test,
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
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_test,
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
    report
).transpose()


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
        y_test == i
    ).astype(int)

    auc_value = roc_auc_score(
        binary_true,
        y_probability[:, i]
    )

    roc_auc_values[class_name] = auc_value

    print(
        f"{class_name:<12}: "
        f"{auc_value:.4f}"
    )


# ============================================================
# SAVE ROC CURVE
# ============================================================

plt.figure(
    figsize=(8, 6)
)

for i, class_name in enumerate(
    CLASS_NAMES
):

    binary_true = (
        y_test == i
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
    "SVM ROC Curve"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "svm_roc_curve.png",
    dpi=300
)

plt.close()


# ============================================================
# PRECISION-RECALL CURVE
# ============================================================

plt.figure(
    figsize=(8, 6)
)

ap_values = {}

for i, class_name in enumerate(
    CLASS_NAMES
):

    binary_true = (
        y_test == i
    ).astype(int)

    precision_curve, recall_curve, _ = (
        precision_recall_curve(
            binary_true,
            y_probability[:, i]
        )
    )

    ap = average_precision_score(
        binary_true,
        y_probability[:, i]
    )

    ap_values[class_name] = ap

    plt.plot(
        recall_curve,
        precision_curve,
        linewidth=2,
        label=(
            f"{class_name} "
            f"(AP={ap:.3f})"
        )
    )

plt.xlabel(
    "Recall"
)

plt.ylabel(
    "Precision"
)

plt.title(
    "SVM Precision-Recall Curve"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "svm_precision_recall_curve.png",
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
    "SVM Confusion Matrix"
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
    RESULTS_DIR / "svm_confusion_matrix.png",
    dpi=300
)

plt.close()


# ============================================================
# SAVE METRICS
# ============================================================

metrics_df = pd.DataFrame(
    {
        "Accuracy": [accuracy],
        "Precision": [precision],
        "Recall": [recall],
        "F1": [f1],
        "Balanced Accuracy": [balanced_accuracy],
        "MCC": [mcc],
        "Cohen Kappa": [kappa]
    }
)

metrics_df.to_csv(
    RESULTS_DIR / "svm_metrics.csv",
    index=False
)


# ============================================================
# SAVE CLASS METRICS
# ============================================================

class_metrics_df = pd.DataFrame(
    {
        "Class": CLASS_NAMES,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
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
    RESULTS_DIR / "svm_class_metrics.csv",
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
    RESULTS_DIR / "svm_confusion_matrix.csv"
)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_df.to_csv(
    RESULTS_DIR / "svm_classification_report.csv"
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame(
    {
        "true_label": y_test,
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
    RESULTS_DIR / "svm_predictions.csv",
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

        "SVM": [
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
    RESULTS_DIR / "svm_final_summary.csv",
    index=False
)


# ============================================================
# COMPLETION
# ============================================================

print()
print("=" * 70)
print("SVM EVALUATION COMPLETED")
print("=" * 70)

print()
print(
    "Results saved to:"
)

print(
    RESULTS_DIR
)

print()
print("Files generated:")

print("  svm_metrics.csv")
print("  svm_class_metrics.csv")
print("  svm_classification_report.csv")
print("  svm_confusion_matrix.csv")
print("  svm_predictions.csv")
print("  svm_final_summary.csv")
print("  svm_roc_curve.png")
print("  svm_precision_recall_curve.png")
print("  svm_confusion_matrix.png")

print()
print("=" * 70)