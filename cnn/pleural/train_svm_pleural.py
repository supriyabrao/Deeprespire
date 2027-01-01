import os
import time
import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    cohen_kappa_score,
    classification_report,
    confusion_matrix
)

import joblib


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"

PLEURAL_DATASET = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "pleural"
)

FEATURE_ROOT = os.path.join(
    PLEURAL_DATASET,
    "logmel_features"
)

TRAIN_CSV = os.path.join(
    PLEURAL_DATASET,
    "train_logmel_manifest.csv"
)

VALIDATION_CSV = os.path.join(
    PLEURAL_DATASET,
    "validation_logmel_manifest.csv"
)

MODEL_ROOT = os.path.join(
    PROJECT_ROOT,
    "models",
    "pleural",
    "svm"
)

RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "results",
    "Pleural",
    "SVM"
)

os.makedirs(
    MODEL_ROOT,
    exist_ok=True
)

os.makedirs(
    RESULT_ROOT,
    exist_ok=True
)


# ============================================================
# OUTPUT FILES
# ============================================================

MODEL_PATH = os.path.join(
    MODEL_ROOT,
    "best_svm_pleural.joblib"
)

SCALER_PATH = os.path.join(
    MODEL_ROOT,
    "svm_scaler_pleural.joblib"
)

HISTORY_PATH = os.path.join(
    RESULT_ROOT,
    "svm_pleural_validation_results.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_HEIGHT = 128
INPUT_WIDTH = 63

EXPECTED_FEATURES = (
    INPUT_HEIGHT *
    INPUT_WIDTH
)

CLASS_NAMES = [
    "Normal",
    "Pleural_abnormality"
]

CLASS_TO_INDEX = {
    "Normal": 0,
    "Pleural_abnormality": 1
}


# ============================================================
# SVM CONFIGURATION
# ============================================================

# RBF kernel is used because lung-sound features
# are not expected to be linearly separable.

SVM_KERNEL = "rbf"

SVM_C = 1.0

SVM_GAMMA = "scale"

SVM_CLASS_WEIGHT = "balanced"

SVM_PROBABILITY = True

SVM_RANDOM_STATE = 42


# ============================================================
# DEVICE NOTE
# ============================================================

print()
print("=" * 70)
print("PLEURAL SVM TRAINING")
print("=" * 70)

print()

print(
    "SVM uses CPU-based scikit-learn implementation."
)


print()
print(
    "Project Root :",
    PROJECT_ROOT
)

print(
    "Dataset Root :",
    PLEURAL_DATASET
)

print(
    "Feature Root :",
    FEATURE_ROOT
)


# ============================================================
# FILE CHECKS
# ============================================================

print()
print(
    "Training CSV:"
)

print(
    TRAIN_CSV
)

print(
    "Exists :",
    os.path.exists(
        TRAIN_CSV
    )
)


print()
print(
    "Validation CSV:"
)

print(
    VALIDATION_CSV
)

print(
    "Exists :",
    os.path.exists(
        VALIDATION_CSV
    )
)


if not os.path.exists(
    TRAIN_CSV
):

    raise FileNotFoundError(
        "Training CSV not found:\n"
        + TRAIN_CSV
    )


if not os.path.exists(
    VALIDATION_CSV
):

    raise FileNotFoundError(
        "Validation CSV not found:\n"
        + VALIDATION_CSV
    )


# ============================================================
# LOAD MANIFEST
# ============================================================

train_df = pd.read_csv(
    TRAIN_CSV
)

val_df = pd.read_csv(
    VALIDATION_CSV
)


# ============================================================
# VERIFY SPLITS
# ============================================================

if "split" in train_df.columns:

    invalid_train = train_df[
        train_df["split"].astype(str)
        != "train"
    ]

    if len(invalid_train) > 0:

        raise ValueError(
            "Training manifest contains "
            "non-training samples."
        )


if "split" in val_df.columns:

    invalid_val = val_df[
        val_df["split"].astype(str)
        != "validation"
    ]

    if len(invalid_val) > 0:

        raise ValueError(
            "Validation manifest contains "
            "non-validation samples."
        )


# ============================================================
# DISPLAY DISTRIBUTIONS
# ============================================================

print()
print(
    "Training Samples :",
    len(train_df)
)

print(
    "Validation Samples :",
    len(val_df)
)


print()
print(
    "Training Distribution:"
)

print(
    train_df[
        "target"
    ].value_counts()
)


print()
print(
    "Validation Distribution:"
)

print(
    val_df[
        "target"
    ].value_counts()
)


# ============================================================
# FEATURE LOADING FUNCTION
# ============================================================

def load_features(
    dataframe,
    split_name
):

    features = []

    labels = []

    total = len(
        dataframe
    )

    print()
    print(
        f"Loading {split_name} features..."
    )


    for index, row in dataframe.iterrows():

        feature_path = os.path.join(
            FEATURE_ROOT,
            str(
                row[
                    "feature_path"
                ]
            )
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
            INPUT_HEIGHT,
            INPUT_WIDTH
        ):

            raise ValueError(
                f"Invalid feature shape "
                f"{feature.shape}:\n"
                f"{feature_path}"
            )


        # ----------------------------------------------------
        # Flatten 128 × 63 Log-Mel
        # into 8,064-dimensional vector.
        # ----------------------------------------------------

        feature = feature.reshape(
            -1
        )


        if feature.shape[0] != (
            EXPECTED_FEATURES
        ):

            raise ValueError(
                "Unexpected feature "
                "dimension."
            )


        features.append(
            feature.astype(
                np.float32
            )
        )


        label = row[
            "target"
        ]


        if label not in CLASS_TO_INDEX:

            raise ValueError(
                f"Unknown target label: "
                f"{label}"
            )


        labels.append(
            CLASS_TO_INDEX[
                label
            ]
        )


        if (
            (index + 1) % 250 == 0
            or
            (index + 1) == total
        ):

            print(
                f"Loaded "
                f"{index + 1}/{total}"
            )


    X = np.asarray(
        features,
        dtype=np.float32
    )


    y = np.asarray(
        labels,
        dtype=np.int64
    )


    print()
    print(
        f"{split_name} feature matrix:"
    )

    print(
        "Shape :",
        X.shape
    )

    print(
        "Labels:",
        y.shape
    )


    return X, y


# ============================================================
# LOAD TRAINING FEATURES
# ============================================================

start_time = time.time()


X_train, y_train = load_features(
    train_df,
    "training"
)


X_val, y_val = load_features(
    val_df,
    "validation"
)


loading_time = (
    time.time()
    -
    start_time
)


print()
print(
    "Feature loading completed in:",
    f"{loading_time:.2f} seconds"
)


# ============================================================
# VERIFY LABEL DISTRIBUTION
# ============================================================

print()
print(
    "Training Labels:"
)

print(
    np.bincount(
        y_train,
        minlength=2
    )
)


print()
print(
    "Validation Labels:"
)

print(
    np.bincount(
        y_val,
        minlength=2
    )
)


# ============================================================
# STANDARDIZATION
# ============================================================

print()
print("=" * 70)
print("FEATURE STANDARDIZATION")
print("=" * 70)


scaler = StandardScaler()


print()
print(
    "Fitting StandardScaler on TRAINING data only..."
)


X_train_scaled = scaler.fit_transform(
    X_train
)


print(
    "Transforming validation data..."
)


X_val_scaled = scaler.transform(
    X_val
)


# ============================================================
# SAVE SCALER
# ============================================================

joblib.dump(
    scaler,
    SCALER_PATH
)


print()
print(
    "Scaler saved:"
)

print(
    SCALER_PATH
)


# ============================================================
# TRAIN SVM
# ============================================================

print()
print("=" * 70)
print("TRAINING RBF SVM")
print("=" * 70)


print()
print(
    "Kernel      :",
    SVM_KERNEL
)

print(
    "C           :",
    SVM_C
)

print(
    "Gamma       :",
    SVM_GAMMA
)

print(
    "Class Weight:",
    SVM_CLASS_WEIGHT
)


print()
print(
    "Training SVM..."
)


start_time = time.time()


svm_model = SVC(

    kernel=SVM_KERNEL,

    C=SVM_C,

    gamma=SVM_GAMMA,

    class_weight=SVM_CLASS_WEIGHT,

    probability=SVM_PROBABILITY,

    random_state=SVM_RANDOM_STATE

)


svm_model.fit(
    X_train_scaled,
    y_train
)


training_time = (
    time.time()
    -
    start_time
)


print()
print(
    "SVM training completed."
)

print(
    "Training Time :",
    f"{training_time:.2f} seconds"
)


# ============================================================
# VALIDATION PREDICTION
# ============================================================

print()
print(
    "Running validation inference..."
)


val_predictions = svm_model.predict(
    X_val_scaled
)


val_probabilities = (
    svm_model.predict_proba(
        X_val_scaled
    )
)


# ============================================================
# VALIDATION METRICS
# ============================================================

val_accuracy = accuracy_score(
    y_val,
    val_predictions
)


val_balanced_accuracy = (
    balanced_accuracy_score(
        y_val,
        val_predictions
    )
)


val_f1 = f1_score(
    y_val,
    val_predictions,
    average="weighted",
    zero_division=0
)


val_mcc = matthews_corrcoef(
    y_val,
    val_predictions
)


val_kappa = cohen_kappa_score(
    y_val,
    val_predictions
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

val_cm = confusion_matrix(
    y_val,
    val_predictions,
    labels=[
        0,
        1
    ]
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("SVM VALIDATION RESULTS")
print("=" * 70)


print()
print(
    "Validation Accuracy        :",
    f"{val_accuracy:.4f}"
)

print(
    "Validation Balanced Acc.   :",
    f"{val_balanced_accuracy:.4f}"
)

print(
    "Validation Weighted F1     :",
    f"{val_f1:.4f}"
)

print(
    "Validation MCC             :",
    f"{val_mcc:.4f}"
)

print(
    "Validation Cohen Kappa     :",
    f"{val_kappa:.4f}"
)


print()
print(
    "Validation Confusion Matrix:"
)


val_cm_df = pd.DataFrame(

    val_cm,

    index=CLASS_NAMES,

    columns=CLASS_NAMES

)


print(
    val_cm_df
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print()
print(
    "Validation Classification Report:"
)


val_report = classification_report(

    y_val,

    val_predictions,

    labels=[
        0,
        1
    ],

    target_names=CLASS_NAMES,

    digits=4,

    zero_division=0

)


print(
    val_report
)


# ============================================================
# CLASS-WISE METRICS
# ============================================================

class_metrics = []


for class_index, class_name in enumerate(
    CLASS_NAMES
):

    tp = val_cm[
        class_index,
        class_index
    ]


    fn = (
        val_cm[
            class_index,
            :
        ].sum()
        -
        tp
    )


    fp = (
        val_cm[
            :,
            class_index
        ].sum()
        -
        tp
    )


    tn = (
        val_cm.sum()
        -
        tp
        -
        fn
        -
        fp
    )


    sensitivity = (

        tp / (tp + fn)

        if (tp + fn) > 0

        else 0.0

    )


    specificity = (

        tn / (tn + fp)

        if (tn + fp) > 0

        else 0.0

    )


    precision_class = (

        tp / (tp + fp)

        if (tp + fp) > 0

        else 0.0

    )


    class_f1 = (

        2
        *
        precision_class
        *
        sensitivity
        /
        (
            precision_class
            +
            sensitivity
        )

        if (
            precision_class
            +
            sensitivity
        ) > 0

        else 0.0

    )


    class_metrics.append({

        "class":
            class_name,

        "TP":
            tp,

        "TN":
            tn,

        "FP":
            fp,

        "FN":
            fn,

        "Sensitivity":
            sensitivity,

        "Specificity":
            specificity,

        "Precision":
            precision_class,

        "F1":
            class_f1,

        "Support":
            int(
                val_cm[
                    class_index,
                    :
                ].sum()
            )

    })


class_metrics_df = pd.DataFrame(
    class_metrics
)


# ============================================================
# SAVE VALIDATION RESULTS
# ============================================================

validation_results = pd.DataFrame([{

    "model":
        "SVM",

    "kernel":
        SVM_KERNEL,

    "C":
        SVM_C,

    "gamma":
        SVM_GAMMA,

    "class_weight":
        SVM_CLASS_WEIGHT,

    "train_samples":
        len(X_train),

    "validation_samples":
        len(X_val),

    "feature_dimension":
        EXPECTED_FEATURES,

    "validation_accuracy":
        val_accuracy,

    "validation_balanced_accuracy":
        val_balanced_accuracy,

    "validation_f1_weighted":
        val_f1,

    "validation_MCC":
        val_mcc,

    "validation_Cohen_Kappa":
        val_kappa,

    "training_time_sec":
        training_time

}])


validation_results.to_csv(
    HISTORY_PATH,
    index=False
)


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    svm_model,
    MODEL_PATH
)


print()
print(
    "SVM model saved:"
)

print(
    MODEL_PATH
)


# ============================================================
# SAVE VALIDATION CONFUSION MATRIX
# ============================================================

val_cm_path = os.path.join(
    RESULT_ROOT,
    "svm_pleural_validation_confusion_matrix.csv"
)

val_cm_df.to_csv(
    val_cm_path
)


# ============================================================
# SAVE CLASS METRICS
# ============================================================

class_metrics_path = os.path.join(
    RESULT_ROOT,
    "svm_pleural_validation_class_metrics.csv"
)

class_metrics_df.to_csv(
    class_metrics_path,
    index=False
)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_path = os.path.join(
    RESULT_ROOT,
    "svm_pleural_validation_report.txt"
)


with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        val_report
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("=" * 70)
print("PLEURAL SVM TRAINING COMPLETED")
print("=" * 70)


print()
print(
    "Validation Accuracy :",
    f"{val_accuracy * 100:.2f}%"
)

print(
    "Validation Balanced Accuracy :",
    f"{val_balanced_accuracy * 100:.2f}%"
)

print(
    "Validation F1 :",
    f"{val_f1:.4f}"
)

print(
    "Validation MCC :",
    f"{val_mcc:.4f}"
)


print()
print(
    "Model:"
)

print(
    MODEL_PATH
)


print()
print(
    "Scaler:"
)

print(
    SCALER_PATH
)


print()
print(
    "Validation Results:"
)

print(
    HISTORY_PATH
)


print()
print(
    "IMPORTANT:"
)

print(
    "The test set has NOT been used."
)

print(
    "The saved SVM and scaler will be used "
    "for the final untouched test evaluation."
)