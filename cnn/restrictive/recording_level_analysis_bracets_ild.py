import os
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    cohen_kappa_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = (
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

DATASET_ROOT = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "restrictive",
    "bracets_ild_v2"
)

RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "results",
    "Restrictive",
    "BRACETS_ILD",
    "CNN_BiLSTM"
)

MANIFEST_PATH = os.path.join(
    DATASET_ROOT,
    "bracets_ild_v2_logmel_manifest.csv"
)


# ============================================================
# LOAD MANIFEST
# ============================================================

print()
print("=" * 80)
print("BRACETS ILD — RECORDING-LEVEL ROBUSTNESS ANALYSIS")
print("=" * 80)


manifest = pd.read_csv(
    MANIFEST_PATH
)


manifest["subject_id"] = (
    manifest[
        "subject_id"
    ]
    .astype(str)
    .str.zfill(2)
)


print()
print(
    "Manifest rows:",
    len(manifest)
)

print(
    "Subjects:",
    manifest[
        "subject_id"
    ].nunique()
)

print(
    "Recordings:",
    manifest[
        "recording_id"
    ].nunique()
)


# ============================================================
# ANALYZE EACH FOLD
# ============================================================

fold_recording_results = []

fold_subject_results = []


for fold in range(1, 6):

    print()
    print("=" * 80)
    print(
        f"FOLD {fold}"
    )
    print("=" * 80)


    prediction_path = os.path.join(
        RESULT_ROOT,
        f"fold_{fold}_lungbeat_predictions.csv"
    )


    if not os.path.exists(
        prediction_path
    ):

        raise FileNotFoundError(
            f"Missing prediction file:\n"
            f"{prediction_path}"
        )


    predictions = pd.read_csv(
        prediction_path
    )


    predictions["subject_id"] = (
        predictions[
            "subject_id"
        ]
        .astype(str)
        .str.zfill(2)
    )


    # --------------------------------------------------------
    # Verify recording_id exists
    # --------------------------------------------------------

    if "recording_id" not in predictions.columns:

        print(
            "Prediction file does not contain "
            "'recording_id'."
        )

        print(
            "Joining recording_id from manifest..."
        )


        manifest_lookup = (
            manifest[
                [
                    "subject_id",
                    "recording_id",
                    "lungbeat_index"
                ]
            ]
            .copy()
        )


        predictions = predictions.merge(
            manifest_lookup,
            on=[
                "subject_id",
                "lungbeat_index"
            ],
            how="left",
            validate="one_to_one"
        )


    # --------------------------------------------------------
    # Check missing recordings
    # --------------------------------------------------------

    missing_recordings = (
        predictions[
            "recording_id"
        ]
        .isna()
        .sum()
    )


    if missing_recordings > 0:

        raise RuntimeError(
            f"Fold {fold}: "
            f"{missing_recordings} predictions "
            f"have no recording_id."
        )


    print(
        "Test LungBeats:",
        len(predictions)
    )

    print(
        "Test recordings:",
        predictions[
            "recording_id"
        ].nunique()
    )

    print(
        "Test subjects:",
        predictions[
            "subject_id"
        ].nunique()
    )


    # ========================================================
    # LUNGBEAT → RECORDING
    # ========================================================

    recording_df = (
        predictions
        .groupby(
            [
                "subject_id",
                "recording_id"
            ],
            as_index=False
        )
        .agg(
            diagnosis=(
                "diagnosis",
                "first"
            ),

            true_label=(
                "label",
                "first"
            ),

            recording_probability_ILD=(
                "predicted_probability_ILD",
                "mean"
            ),

            lungbeat_count=(
                "predicted_probability_ILD",
                "size"
            )
        )
    )


    recording_df[
        "recording_prediction"
    ] = (
        recording_df[
            "recording_probability_ILD"
        ] >= 0.50
    ).astype(int)


    recording_df[
        "fold"
    ] = fold


    # --------------------------------------------------------
    # Save recording predictions
    # --------------------------------------------------------

    recording_path = os.path.join(
        RESULT_ROOT,
        f"fold_{fold}_recording_predictions.csv"
    )


    recording_df.to_csv(
        recording_path,
        index=False
    )


    # ========================================================
    # RECORDING-LEVEL METRICS
    # ========================================================

    y_true_recording = (
        recording_df[
            "true_label"
        ].values
    )

    y_pred_recording = (
        recording_df[
            "recording_prediction"
        ].values
    )

    y_prob_recording = (
        recording_df[
            "recording_probability_ILD"
        ].values
    )


    cm = confusion_matrix(
        y_true_recording,
        y_pred_recording,
        labels=[0, 1]
    )


    tn, fp, fn, tp = (
        cm.ravel()
    )


    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0.0
    )


    recording_metrics = {

        "fold":
            fold,

        "recordings":
            len(recording_df),

        "accuracy":
            accuracy_score(
                y_true_recording,
                y_pred_recording
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true_recording,
                y_pred_recording
            ),

        "precision":
            precision_score(
                y_true_recording,
                y_pred_recording,
                zero_division=0
            ),

        "sensitivity":
            recall_score(
                y_true_recording,
                y_pred_recording,
                zero_division=0
            ),

        "specificity":
            specificity,

        "f1":
            f1_score(
                y_true_recording,
                y_pred_recording,
                zero_division=0
            ),

        "mcc":
            matthews_corrcoef(
                y_true_recording,
                y_pred_recording
            ),

        "kappa":
            cohen_kappa_score(
                y_true_recording,
                y_pred_recording
            ),

        "roc_auc":
            (
                roc_auc_score(
                    y_true_recording,
                    y_prob_recording
                )
                if len(
                    np.unique(
                        y_true_recording
                    )
                ) == 2
                else np.nan
            ),

        "tn":
            int(tn),

        "fp":
            int(fp),

        "fn":
            int(fn),

        "tp":
            int(tp)
    }


    fold_recording_results.append(
        recording_metrics
    )


    print()
    print(
        "Recording-level:"
    )

    print(
        f"Accuracy       : "
        f"{recording_metrics['accuracy']:.4f}"
    )

    print(
        f"Balanced Acc   : "
        f"{recording_metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Sensitivity    : "
        f"{recording_metrics['sensitivity']:.4f}"
    )

    print(
        f"Specificity    : "
        f"{recording_metrics['specificity']:.4f}"
    )

    print(
        f"F1             : "
        f"{recording_metrics['f1']:.4f}"
    )

    print(
        f"ROC-AUC        : "
        f"{recording_metrics['roc_auc']:.4f}"
    )


    # ========================================================
    # RECORDING → SUBJECT
    # ========================================================

    subject_df = (
        recording_df
        .groupby(
            "subject_id",
            as_index=False
        )
        .agg(

            diagnosis=(
                "diagnosis",
                "first"
            ),

            true_label=(
                "true_label",
                "first"
            ),

            subject_probability_ILD=(
                "recording_probability_ILD",
                "mean"
            ),

            recording_count=(
                "recording_id",
                "nunique"
            ),

            total_lungbeats=(
                "lungbeat_count",
                "sum"
            )
        )
    )


    subject_df[
        "subject_prediction"
    ] = (
        subject_df[
            "subject_probability_ILD"
        ] >= 0.50
    ).astype(int)


    subject_df[
        "fold"
    ] = fold


    # --------------------------------------------------------
    # Save subject predictions
    # --------------------------------------------------------

    subject_path = os.path.join(
        RESULT_ROOT,
        f"fold_{fold}_recording_aggregated_subject_predictions.csv"
    )


    subject_df.to_csv(
        subject_path,
        index=False
    )


    # ========================================================
    # SUBJECT-LEVEL METRICS
    # ========================================================

    y_true_subject = (
        subject_df[
            "true_label"
        ].values
    )

    y_pred_subject = (
        subject_df[
            "subject_prediction"
        ].values
    )

    y_prob_subject = (
        subject_df[
            "subject_probability_ILD"
        ].values
    )


    cm = confusion_matrix(
        y_true_subject,
        y_pred_subject,
        labels=[0, 1]
    )


    tn, fp, fn, tp = (
        cm.ravel()
    )


    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0.0
    )


    subject_metrics = {

        "fold":
            fold,

        "subjects":
            len(subject_df),

        "accuracy":
            accuracy_score(
                y_true_subject,
                y_pred_subject
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true_subject,
                y_pred_subject
            ),

        "precision":
            precision_score(
                y_true_subject,
                y_pred_subject,
                zero_division=0
            ),

        "sensitivity":
            recall_score(
                y_true_subject,
                y_pred_subject,
                zero_division=0
            ),

        "specificity":
            specificity,

        "f1":
            f1_score(
                y_true_subject,
                y_pred_subject,
                zero_division=0
            ),

        "mcc":
            matthews_corrcoef(
                y_true_subject,
                y_pred_subject
            ),

        "kappa":
            cohen_kappa_score(
                y_true_subject,
                y_pred_subject
            ),

        "roc_auc":
            (
                roc_auc_score(
                    y_true_subject,
                    y_prob_subject
                )
                if len(
                    np.unique(
                        y_true_subject
                    )
                ) == 2
                else np.nan
            ),

        "tn":
            int(tn),

        "fp":
            int(fp),

        "fn":
            int(fn),

        "tp":
            int(tp)
    }


    fold_subject_results.append(
        subject_metrics
    )


    print()
    print(
        "Recording → Subject:"
    )

    print(
        f"Accuracy       : "
        f"{subject_metrics['accuracy']:.4f}"
    )

    print(
        f"Balanced Acc   : "
        f"{subject_metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Sensitivity    : "
        f"{subject_metrics['sensitivity']:.4f}"
    )

    print(
        f"Specificity    : "
        f"{subject_metrics['specificity']:.4f}"
    )

    print(
        f"F1             : "
        f"{subject_metrics['f1']:.4f}"
    )

    print(
        f"ROC-AUC        : "
        f"{subject_metrics['roc_auc']:.4f}"
    )


# ============================================================
# SAVE FOLD RESULTS
# ============================================================

recording_metrics_df = pd.DataFrame(
    fold_recording_results
)

subject_metrics_df = pd.DataFrame(
    fold_subject_results
)


recording_metrics_path = os.path.join(
    RESULT_ROOT,
    "recording_level_fold_metrics.csv"
)

subject_metrics_path = os.path.join(
    RESULT_ROOT,
    "recording_to_subject_fold_metrics.csv"
)


recording_metrics_df.to_csv(
    recording_metrics_path,
    index=False
)

subject_metrics_df.to_csv(
    subject_metrics_path,
    index=False
)


# ============================================================
# POOLED RECORDING → SUBJECT ANALYSIS
# ============================================================

all_subject_predictions = []


for fold in range(1, 6):

    path = os.path.join(
        RESULT_ROOT,
        f"fold_{fold}_recording_aggregated_subject_predictions.csv"
    )

    df = pd.read_csv(
        path
    )

    all_subject_predictions.append(
        df
    )


pooled = pd.concat(
    all_subject_predictions,
    ignore_index=True
)


# Every subject must appear once.

counts = (
    pooled[
        "subject_id"
    ]
    .value_counts()
)


if not (
    counts == 1
).all():

    raise RuntimeError(
        "Pooled subject predictions "
        "contain duplicate subjects."
    )


# ============================================================
# FINAL POOLED METRICS
# ============================================================

y_true = (
    pooled[
        "true_label"
    ].values
)

y_pred = (
    pooled[
        "subject_prediction"
    ].values
)

y_prob = (
    pooled[
        "subject_probability_ILD"
    ].values
)


cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)


tn, fp, fn, tp = (
    cm.ravel()
)


specificity = (
    tn / (tn + fp)
    if tn + fp > 0
    else 0.0
)


final_metrics = {

    "subjects":
        len(pooled),

    "accuracy":
        accuracy_score(
            y_true,
            y_pred
        ),

    "balanced_accuracy":
        balanced_accuracy_score(
            y_true,
            y_pred
        ),

    "precision":
        precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

    "sensitivity":
        recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

    "specificity":
        specificity,

    "f1":
        f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

    "mcc":
        matthews_corrcoef(
            y_true,
            y_pred
        ),

    "kappa":
        cohen_kappa_score(
            y_true,
            y_pred
        ),

    "roc_auc":
        roc_auc_score(
            y_true,
            y_prob
        ),

    "tn":
        int(tn),

    "fp":
        int(fp),

    "fn":
        int(fn),

    "tp":
        int(tp)
}


final_metrics_df = pd.DataFrame(
    [final_metrics]
)


final_metrics_path = os.path.join(
    RESULT_ROOT,
    "recording_to_subject_final_pooled_metrics.csv"
)


pooled_predictions_path = os.path.join(
    RESULT_ROOT,
    "recording_to_subject_all_subject_predictions.csv"
)


final_metrics_df.to_csv(
    final_metrics_path,
    index=False
)

pooled.to_csv(
    pooled_predictions_path,
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("=" * 80)
print("FINAL RECORDING → SUBJECT RESULT")
print("=" * 80)

print()

for key, value in final_metrics.items():

    print(
        f"{key:22s}: {value}"
    )


print()
print(
    "Confusion Matrix:"
)

print(
    cm
)

print()
print(
    "Saved:"
)

print(
    recording_metrics_path
)

print(
    subject_metrics_path
)

print(
    final_metrics_path
)

print(
    pooled_predictions_path
)

print()
print("=" * 80)
print("RECORDING-LEVEL ANALYSIS COMPLETED")
print("=" * 80)