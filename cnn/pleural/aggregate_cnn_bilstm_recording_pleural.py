import os
import numpy as np
import pandas as pd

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

PREDICTION_FILE = os.path.join(
    PROJECT_ROOT,
    "results",
    "Pleural",
    "CNN_BiLSTM",
    "cnn_bilstm_pleural_test_predictions.csv"
)

RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "results",
    "Pleural",
    "Recording_Level",
    "CNN_BiLSTM"
)

os.makedirs(
    RESULT_ROOT,
    exist_ok=True
)


# ============================================================
# OUTPUT FILES
# ============================================================

RECORDING_PREDICTIONS = os.path.join(
    RESULT_ROOT,
    "cnn_bilstm_recording_level_predictions.csv"
)

AGGREGATION_METRICS = os.path.join(
    RESULT_ROOT,
    "cnn_bilstm_recording_level_metrics.csv"
)

CONFUSION_DIR = os.path.join(
    RESULT_ROOT,
    "confusion_matrices"
)

os.makedirs(
    CONFUSION_DIR,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

CLASS_NAMES = [
    "Normal",
    "Pleural_abnormality"
]

CLASS_TO_INDEX = {
    "Normal": 0,
    "Pleural_abnormality": 1
}


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 75)
print("PLEURAL RECORDING-LEVEL AGGREGATION")
print("CNN-BiLSTM LUNGBEAT PREDICTIONS")
print("=" * 75)

print()
print("Prediction File:")
print(PREDICTION_FILE)

print(
    "Exists :",
    os.path.exists(PREDICTION_FILE)
)


# ============================================================
# FILE CHECK
# ============================================================

if not os.path.exists(
    PREDICTION_FILE
):

    raise FileNotFoundError(
        f"CNN-BiLSTM prediction file not found:\n"
        f"{PREDICTION_FILE}"
    )


# ============================================================
# LOAD SEGMENT PREDICTIONS
# ============================================================

df = pd.read_csv(
    PREDICTION_FILE
)


print()
print(
    "Input Prediction Columns:"
)

print(
    list(df.columns)
)

print()
print(
    "Total LungBeat Predictions :",
    len(df)
)


# ============================================================
# FIND RECORDING IDENTIFIER
# ============================================================

possible_recording_columns = [

    "recording_id",
    "recording",
    "recording_ID",
    "patient_or_case_id",
    "patient_id",
    "case_id"

]


recording_column = None


for column in possible_recording_columns:

    if column in df.columns:

        recording_column = column

        break


if recording_column is None:

    raise ValueError(
        "\nCould not identify the recording identifier.\n"
        "Expected one of:\n"
        +
        "\n".join(
            possible_recording_columns
        )
        +
        "\n\nAvailable columns:\n"
        +
        "\n".join(
            df.columns.astype(str)
        )
    )


print()
print(
    "Recording Identifier Column :",
    recording_column
)


# ============================================================
# FIND TRUE LABEL
# ============================================================

true_label_column = None


for column in [
    "true_label",
    "target",
    "label"
]:

    if column in df.columns:

        true_label_column = column

        break


if true_label_column is None:

    raise ValueError(
        "Could not identify true-label column."
    )


print(
    "True Label Column            :",
    true_label_column
)


# ============================================================
# FIND PROBABILITY COLUMN
# ============================================================

probability_column = None


for column in [

    "prob_pleural_abnormality",
    "probability_pleural_abnormality",
    "pleural_probability",
    "prob_1"

]:

    if column in df.columns:

        probability_column = column

        break


if probability_column is None:

    raise ValueError(
        "Could not identify the "
        "Pleural abnormality probability column.\n"
        "Available columns:\n"
        +
        "\n".join(
            df.columns.astype(str)
        )
    )


print(
    "Probability Column           :",
    probability_column
)


# ============================================================
# FIND PREDICTED LABEL
# ============================================================

predicted_label_column = None


for column in [

    "predicted_label",
    "prediction",
    "predicted"

]:

    if column in df.columns:

        predicted_label_column = column

        break


print(
    "Predicted Label Column       :",
    predicted_label_column
)


# ============================================================
# BASIC DATA VALIDATION
# ============================================================

if df[recording_column].isna().any():

    raise ValueError(
        "Some LungBeat samples have missing "
        "recording identifiers."
    )


if df[true_label_column].isna().any():

    raise ValueError(
        "Some LungBeat samples have missing labels."
    )


if df[probability_column].isna().any():

    raise ValueError(
        "Some LungBeat samples have missing "
        "probabilities."
    )


# ============================================================
# NORMALIZE LABELS
# ============================================================

def convert_label(
    value
):

    if isinstance(
        value,
        str
    ):

        value = value.strip()

        if value in CLASS_TO_INDEX:

            return CLASS_TO_INDEX[
                value
            ]

        if value.lower() == "normal":

            return 0

        if value.lower() in [
            "pleural_abnormality",
            "pleural abnormality"
        ]:

            return 1


    if value in [
        0,
        1
    ]:

        return int(value)


    raise ValueError(
        f"Unknown label: {value}"
    )


df[
    "_true_numeric"
] = df[
    true_label_column
].apply(
    convert_label
)


# ============================================================
# CONVERT PROBABILITIES
# ============================================================

df[
    "_pleural_probability"
] = pd.to_numeric(
    df[
        probability_column
    ],
    errors="coerce"
)


if df[
    "_pleural_probability"
].isna().any():

    raise ValueError(
        "Invalid probability values detected."
    )


# ============================================================
# CHECK PROBABILITY RANGE
# ============================================================

if (

    (
        df[
            "_pleural_probability"
        ] < 0
    ).any()

    or

    (
        df[
            "_pleural_probability"
        ] > 1
    ).any()

):

    raise ValueError(
        "Probability values must be between "
        "0 and 1."
    )


# ============================================================
# SORT LUNGBEATS
# ============================================================

# If segment index / start time exists,
# use it to preserve temporal ordering.

sort_columns = []


for column in [

    "recording_id",
    "segment_index",
    "segment_id",
    "start_time",
    "start_sec",
    "window_start"

]:

    if column in df.columns:

        if column == recording_column:

            sort_columns.append(
                column
            )

        elif column in df.columns:

            sort_columns.append(
                column
            )


if len(sort_columns) > 0:

    try:

        df = df.sort_values(
            sort_columns
        ).reset_index(
            drop=True
        )

    except Exception:

        pass


# ============================================================
# RECORDING STATISTICS
# ============================================================

recording_counts = (
    df[
        recording_column
    ]
    .nunique()
)


print()
print(
    "Unique Recordings :",
    recording_counts
)


print()
print(
    "LungBeats per Recording:"
)

beats_per_recording = (
    df.groupby(
        recording_column
    )
    .size()
)


print(
    beats_per_recording.describe()
)


print()
print(
    "Minimum LungBeats :",
    beats_per_recording.min()
)

print(
    "Maximum LungBeats :",
    beats_per_recording.max()
)

print(
    "Mean LungBeats    :",
    f"{beats_per_recording.mean():.2f}"
)


# ============================================================
# CHECK RECORDING LABEL CONSISTENCY
# ============================================================

label_counts = (
    df.groupby(
        recording_column
    )[
        "_true_numeric"
    ]
    .nunique()
)


inconsistent_recordings = (
    label_counts[
        label_counts > 1
    ]
)


print()
print(
    "Recording Label Consistency Check"
)

print(
    "Inconsistent Recordings :",
    len(
        inconsistent_recordings
    )
)


if len(
    inconsistent_recordings
) > 0:

    print()
    print(
        "WARNING:"
    )

    print(
        "Some recordings contain "
        "multiple ground-truth labels."
    )

    print(
        inconsistent_recordings
    )

    raise ValueError(
        "Recording labels are inconsistent. "
        "Aggregation cannot safely continue."
    )


# ============================================================
# RECORDING-LEVEL GROUND TRUTH
# ============================================================

recording_truth = (
    df.groupby(
        recording_column
    )[
        "_true_numeric"
    ]
    .first()
)


# ============================================================
# AGGREGATION FUNCTION
# ============================================================

def evaluate_method(
    method_name,
    recording_prediction,
    recording_probability
):

    y_true = (
        recording_truth
        .loc[
            recording_prediction.index
        ]
        .values
    )

    y_pred = (
        recording_prediction
        .values
    )

    y_prob = (
        recording_probability
        .values
    )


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


    balanced_accuracy = (
        balanced_accuracy_score(
            y_true,
            y_pred
        )
    )


    mcc = matthews_corrcoef(
        y_true,
        y_pred
    )


    kappa = cohen_kappa_score(
        y_true,
        y_pred
    )


    try:

        roc_auc = roc_auc_score(
            y_true,
            y_prob
        )

    except Exception:

        roc_auc = np.nan


    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[
            0,
            1
        ]
    )


    # --------------------------------------------------------
    # Pleural sensitivity
    # --------------------------------------------------------

    tn = cm[0, 0]
    fp = cm[0, 1]
    fn = cm[1, 0]
    tp = cm[1, 1]


    pleural_sensitivity = (

        tp / (tp + fn)

        if (tp + fn) > 0

        else 0
    )


    pleural_specificity = (

        tn / (tn + fp)

        if (tn + fp) > 0

        else 0
    )


    # --------------------------------------------------------
    # Save confusion matrix
    # --------------------------------------------------------

    safe_name = (
        method_name
        .replace(
            " ",
            "_"
        )
        .replace(
            "-",
            "_"
        )
    )


    cm_path = os.path.join(
        CONFUSION_DIR,
        f"{safe_name}_confusion_matrix.csv"
    )


    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        cm_path
    )


    return {

        "aggregation_method":
            method_name,

        "recordings":
            len(y_true),

        "accuracy":
            accuracy,

        "precision_weighted":
            precision,

        "recall_weighted":
            recall,

        "f1_weighted":
            f1,

        "balanced_accuracy":
            balanced_accuracy,

        "MCC":
            mcc,

        "Cohen_Kappa":
            kappa,

        "ROC_AUC":
            roc_auc,

        "pleural_sensitivity":
            pleural_sensitivity,

        "pleural_specificity":
            pleural_specificity,

        "TP_pleural":
            tp,

        "TN_pleural":
            tn,

        "FP_pleural":
            fp,

        "FN_pleural":
            fn

    }


# ============================================================
# AGGREGATION 1 — MEAN PROBABILITY
# ============================================================

mean_probability = (
    df.groupby(
        recording_column
    )[
        "_pleural_probability"
    ]
    .mean()
)


mean_prediction = (
    (
        mean_probability
        >= 0.5
    )
    .astype(int)
)


# ============================================================
# AGGREGATION 2 — MAX PROBABILITY
# ============================================================

max_probability = (
    df.groupby(
        recording_column
    )[
        "_pleural_probability"
    ]
    .max()
)


max_prediction = (
    (
        max_probability
        >= 0.5
    )
    .astype(int)
)


# ============================================================
# AGGREGATION 3 — MAJORITY VOTE
# ============================================================

segment_prediction = (
    (
        df[
            "_pleural_probability"
        ]
        >= 0.5
    )
    .astype(int)
)


df[
    "_segment_prediction"
] = segment_prediction


majority_prediction = (
    df.groupby(
        recording_column
    )[
        "_segment_prediction"
    ]
    .mean()
)


majority_prediction = (
    (
        majority_prediction
        >= 0.5
    )
    .astype(int)
)


# ============================================================
# AGGREGATION 4 — TOP-K MEAN
# ============================================================

def top_k_mean_probability(
    group
):

    probabilities = np.sort(
        group[
            "_pleural_probability"
        ].values
    )

    k = max(
        1,
        int(
            np.ceil(
                len(probabilities)
                *
                0.25
            )
        )
    )

    return probabilities[
        -k:
    ].mean()


top25_probability = (
    df.groupby(
        recording_column
    )
    .apply(
        top_k_mean_probability,
        include_groups=False
    )
)


top25_prediction = (
    (
        top25_probability
        >= 0.5
    )
    .astype(int)
)


# ============================================================
# EVALUATE ALL METHODS
# ============================================================

results = []


results.append(
    evaluate_method(
        "Mean Probability",
        mean_prediction,
        mean_probability
    )
)


results.append(
    evaluate_method(
        "Maximum Probability",
        max_prediction,
        max_probability
    )
)


results.append(
    evaluate_method(
        "Majority Vote",
        majority_prediction,
        majority_prediction.astype(float)
    )
)


results.append(
    evaluate_method(
        "Top 25 Percent Mean",
        top25_prediction,
        top25_probability
    )
)


results_df = pd.DataFrame(
    results
)


# ============================================================
# RECORDING-LEVEL PREDICTION TABLE
# ============================================================

recording_results = pd.DataFrame(
    index=recording_truth.index
)


recording_results[
    "true_label_index"
] = recording_truth


recording_results[
    "true_label"
] = [
    CLASS_NAMES[
        value
    ]
    for value in recording_truth
]


recording_results[
    "num_lungbeats"
] = (
    beats_per_recording
)


recording_results[
    "mean_probability"
] = (
    mean_probability
)


recording_results[
    "mean_prediction_index"
] = (
    mean_prediction
)


recording_results[
    "mean_prediction"
] = [
    CLASS_NAMES[
        value
    ]
    for value in mean_prediction
]


recording_results[
    "max_probability"
] = (
    max_probability
)


recording_results[
    "max_prediction_index"
] = (
    max_prediction
)


recording_results[
    "max_prediction"
] = [
    CLASS_NAMES[
        value
    ]
    for value in max_prediction
]


recording_results[
    "majority_vote_ratio"
] = (
    majority_prediction
)


recording_results[
    "majority_prediction_index"
] = (
    majority_prediction
)


recording_results[
    "majority_prediction"
] = [
    CLASS_NAMES[
        value
    ]
    for value in majority_prediction
]


recording_results[
    "top25_probability"
] = (
    top25_probability
)


recording_results[
    "top25_prediction_index"
] = (
    top25_prediction
)


recording_results[
    "top25_prediction"
] = [
    CLASS_NAMES[
        value
    ]
    for value in top25_prediction
]


recording_results.to_csv(
    RECORDING_PREDICTIONS
)


# ============================================================
# SAVE METRICS
# ============================================================

results_df.to_csv(
    AGGREGATION_METRICS,
    index=False
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 75)
print("RECORDING-LEVEL RESULTS")
print("=" * 75)

print()

print(
    results_df[
        [
            "aggregation_method",
            "recordings",
            "accuracy",
            "balanced_accuracy",
            "f1_weighted",
            "MCC",
            "ROC_AUC",
            "pleural_sensitivity"
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# BEST METHOD BY BALANCED ACCURACY
# ============================================================

best_index = (
    results_df[
        "balanced_accuracy"
    ]
    .idxmax()
)


best_method = (
    results_df.loc[
        best_index,
        "aggregation_method"
    ]
)


print()
print(
    "Best Recording-Level Method "
    "by Balanced Accuracy:"
)

print(
    best_method
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("=" * 75)
print("RECORDING-LEVEL AGGREGATION COMPLETED")
print("=" * 75)

print()
print(
    "Recording predictions:"
)

print(
    RECORDING_PREDICTIONS
)

print()
print(
    "Aggregation metrics:"
)

print(
    AGGREGATION_METRICS
)

print()
print(
    "Confusion matrices:"
)

print(
    CONFUSION_DIR
)

print()
print(
    "IMPORTANT:"
)

print(
    "This analysis uses predictions from the "
    "already-trained CNN-BiLSTM checkpoint."
)

print(
    "No model retraining was performed."
)

print(
    "No test labels were used for model training "
    "or checkpoint selection."
)