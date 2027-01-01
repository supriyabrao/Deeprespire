import os
import numpy as np
import pandas as pd
import joblib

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
    roc_auc_score
)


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

TEST_CSV = os.path.join(
    PLEURAL_DATASET,
    "test_logmel_manifest.csv"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "pleural",
    "svm",
    "best_svm_pleural.joblib"
)

SCALER_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "pleural",
    "svm",
    "svm_scaler_pleural.joblib"
)

RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "results",
    "Pleural",
    "SVM"
)

os.makedirs(
    RESULT_ROOT,
    exist_ok=True
)


# ============================================================
# OUTPUT FILES
# ============================================================

PREDICTIONS_PATH = os.path.join(
    RESULT_ROOT,
    "svm_pleural_test_predictions.csv"
)

METRICS_PATH = os.path.join(
    RESULT_ROOT,
    "svm_pleural_test_metrics.csv"
)

CONFUSION_PATH = os.path.join(
    RESULT_ROOT,
    "svm_pleural_test_confusion_matrix.csv"
)

CLASS_METRICS_PATH = os.path.join(
    RESULT_ROOT,
    "svm_pleural_test_class_metrics.csv"
)

REPORT_PATH = os.path.join(
    RESULT_ROOT,
    "svm_pleural_test_classification_report.txt"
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
# START
# ============================================================

print()
print("=" * 70)
print("PLEURAL SVM TEST EVALUATION")
print("=" * 70)

print()
print("Test CSV:")
print(TEST_CSV)
print("Exists :", os.path.exists(TEST_CSV))

print()
print("SVM Model:")
print(MODEL_PATH)
print("Exists :", os.path.exists(MODEL_PATH))

print()
print("Scaler:")
print(SCALER_PATH)
print("Exists :", os.path.exists(SCALER_PATH))


# ============================================================
# SAFETY CHECKS
# ============================================================

if not os.path.exists(TEST_CSV):
    raise FileNotFoundError(
        "Test CSV not found:\n" + TEST_CSV
    )

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "SVM model not found:\n" + MODEL_PATH
    )

if not os.path.exists(SCALER_PATH):
    raise FileNotFoundError(
        "SVM scaler not found:\n" + SCALER_PATH
    )


# ============================================================
# LOAD TEST MANIFEST
# ============================================================

test_df = pd.read_csv(
    TEST_CSV
)


# ============================================================
# VERIFY TEST SPLIT
# ============================================================

if "split" in test_df.columns:

    invalid_test = test_df[
        test_df["split"].astype(str)
        != "test"
    ]

    if len(invalid_test) > 0:

        raise ValueError(
            "Test manifest contains "
            "non-test samples."
        )


# ============================================================
# DISPLAY TEST DISTRIBUTION
# ============================================================

print()
print(
    "Testing Samples :",
    len(test_df)
)

print()
print(
    "Test Distribution:"
)

print(
    test_df[
        "target"
    ].value_counts()
)


# ============================================================
# VERIFY EXPECTED TEST SIZE
# ============================================================

if len(test_df) != 501:

    print()
    print(
        "WARNING:"
    )

    print(
        "Expected 501 test segments, "
        f"but found {len(test_df)}."
    )


# ============================================================
# LOAD TEST FEATURES
# ============================================================

print()
print(
    "Loading test features..."
)


features = []
labels = []


total = len(
    test_df
)


for index, row in test_df.iterrows():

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


    # --------------------------------------------------------
    # Flatten Log-Mel
    # 128 × 63 → 8064
    # --------------------------------------------------------

    feature = feature.reshape(
        -1
    )


    if len(feature) != (
        EXPECTED_FEATURES
    ):

        raise ValueError(
            f"Unexpected feature dimension "
            f"{len(feature)}"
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
        (index + 1) % 100 == 0
        or
        (index + 1) == total
    ):

        print(
            f"Loaded "
            f"{index + 1}/{total}"
        )


X_test = np.asarray(
    features,
    dtype=np.float32
)

y_test = np.asarray(
    labels,
    dtype=np.int64
)


print()
print(
    "Test Feature Matrix:"
)

print(
    "Shape :",
    X_test.shape
)

print(
    "Labels:",
    y_test.shape
)


# ============================================================
# LOAD SCALER
# ============================================================

print()
print(
    "Loading scaler..."
)


scaler = joblib.load(
    SCALER_PATH
)


print(
    "Scaler loaded successfully."
)


# ============================================================
# SCALE TEST DATA
# ============================================================

print()
print(
    "Applying training-fitted scaler..."
)


X_test_scaled = scaler.transform(
    X_test
)


print(
    "Test scaling completed."
)


# ============================================================
# LOAD SVM
# ============================================================

print()
print(
    "Loading SVM model..."
)


svm_model = joblib.load(
    MODEL_PATH
)


print(
    "SVM loaded successfully."
)


# ============================================================
# INFERENCE
# ============================================================

print()
print(
    "Running test inference..."
)


y_pred = svm_model.predict(
    X_test_scaled
)


# ------------------------------------------------------------
# Probability / decision values
# ------------------------------------------------------------

try:

    y_prob = svm_model.predict_proba(
        X_test_scaled
    )

    roc_auc = roc_auc_score(
        y_test,
        y_prob[:, 1]
    )

except Exception as e:

    print()
    print(
        "Probability calculation warning:"
    )

    print(
        str(e)
    )

    y_prob = None

    try:

        decision_scores = (
            svm_model.decision_function(
                X_test_scaled
            )
        )

        roc_auc = roc_auc_score(
            y_test,
            decision_scores
        )

    except Exception:

        roc_auc = np.nan


# ============================================================
# VERIFY PREDICTIONS
# ============================================================

print()
print(
    "Inference Completed Successfully"
)

print(
    "Prediction Shape :",
    y_pred.shape
)

print(
    "Target Shape     :",
    y_test.shape
)

if y_prob is not None:

    print(
        "Probability Shape:",
        y_prob.shape
    )


# ============================================================
# OVERALL METRICS
# ============================================================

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


balanced_accuracy = (
    balanced_accuracy_score(
        y_test,
        y_pred
    )
)


mcc = matthews_corrcoef(
    y_test,
    y_pred
)


cohen_kappa = cohen_kappa_score(
    y_test,
    y_pred
)


# ============================================================
# PRINT OVERALL METRICS
# ============================================================

print()
print("=" * 70)
print("SVM TEST RESULTS")
print("=" * 70)

print()

print(
    "Accuracy                 :",
    f"{accuracy:.4f}"
)

print(
    "Precision                :",
    f"{precision:.4f}"
)

print(
    "Recall                   :",
    f"{recall:.4f}"
)

print(
    "F1                       :",
    f"{f1:.4f}"
)

print(
    "Balanced Accuracy        :",
    f"{balanced_accuracy:.4f}"
)

print(
    "MCC                      :",
    f"{mcc:.4f}"
)

print(
    "Cohen Kappa              :",
    f"{cohen_kappa:.4f}"
)

print(
    "ROC-AUC                  :",
    f"{roc_auc:.4f}"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[
        0,
        1
    ]
)


print()
print(
    "Confusion Matrix:"
)


cm_df = pd.DataFrame(

    cm,

    index=CLASS_NAMES,

    columns=CLASS_NAMES

)


print(
    cm_df
)


# ============================================================
# CLASS-WISE METRICS
# ============================================================

print()
print(
    "Class-wise Results:"
)


class_metrics = []


for class_index, class_name in enumerate(
    CLASS_NAMES
):

    tp = cm[
        class_index,
        class_index
    ]


    fn = (
        cm[
            class_index,
            :
        ].sum()
        -
        tp
    )


    fp = (
        cm[
            :,
            class_index
        ].sum()
        -
        tp
    )


    tn = (
        cm.sum()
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


    f1_class = (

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


    print()
    print(
        class_name
    )

    print(
        "Sensitivity =",
        f"{sensitivity:.4f}"
    )

    print(
        "Specificity =",
        f"{specificity:.4f}"
    )

    print(
        "Precision   =",
        f"{precision_class:.4f}"
    )

    print(
        "F1          =",
        f"{f1_class:.4f}"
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
            f1_class,

        "Support":
            int(
                cm[
                    class_index,
                    :
                ].sum()
            )

    })


class_metrics_df = pd.DataFrame(
    class_metrics
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

classification_text = classification_report(

    y_test,

    y_pred,

    labels=[
        0,
        1
    ],

    target_names=CLASS_NAMES,

    digits=4,

    zero_division=0

)


print()
print(
    "Classification Report:"
)

print(
    classification_text
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_df = test_df.copy()


prediction_df[
    "true_index"
] = y_test


prediction_df[
    "predicted_index"
] = y_pred


prediction_df[
    "true_label"
] = [

    CLASS_NAMES[
        value
    ]

    for value in y_test

]


prediction_df[
    "predicted_label"
] = [

    CLASS_NAMES[
        value
    ]

    for value in y_pred

]


if y_prob is not None:

    prediction_df[
        "prob_normal"
    ] = y_prob[
        :,
        0
    ]


    prediction_df[
        "prob_pleural_abnormality"
    ] = y_prob[
        :,
        1
    ]


prediction_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)


# ============================================================
# SAVE METRICS
# ============================================================

metrics_df = pd.DataFrame([{

    "model":
        "SVM",

    "kernel":
        getattr(
            svm_model,
            "kernel",
            "Unknown"
        ),

    "C":
        getattr(
            svm_model,
            "C",
            np.nan
        ),

    "gamma":
        getattr(
            svm_model,
            "gamma",
            "Unknown"
        ),

    "test_samples":
        len(test_df),

    "test_accuracy":
        accuracy,

    "test_precision_weighted":
        precision,

    "test_recall_weighted":
        recall,

    "test_f1_weighted":
        f1,

    "balanced_accuracy":
        balanced_accuracy,

    "MCC":
        mcc,

    "Cohen_Kappa":
        cohen_kappa,

    "ROC_AUC":
        roc_auc

}])


metrics_df.to_csv(
    METRICS_PATH,
    index=False
)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

cm_df.to_csv(
    CONFUSION_PATH
)


# ============================================================
# SAVE CLASS METRICS
# ============================================================

class_metrics_df.to_csv(
    CLASS_METRICS_PATH,
    index=False
)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        classification_text
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("=" * 70)
print("PLEURAL SVM TEST EVALUATION COMPLETED")
print("=" * 70)

print()

print(
    "Results saved to:"
)

print(
    RESULT_ROOT
)

print()

print(
    "Predictions:"
)

print(
    PREDICTIONS_PATH
)

print()

print(
    "Metrics:"
)

print(
    METRICS_PATH
)

print()

print(
    "Confusion Matrix:"
)

print(
    CONFUSION_PATH
)

print()

print(
    "Class Metrics:"
)

print(
    CLASS_METRICS_PATH
)

print()

print(
    "Classification Report:"
)

print(
    REPORT_PATH
)

print()
print(
    "IMPORTANT:"
)

print(
    "This is the untouched test-set evaluation."
)

print(
    "The SVM was selected/trained without using "
    "the test set."
)