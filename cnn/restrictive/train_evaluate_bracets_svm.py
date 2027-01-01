import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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


# ================================================================
# PATHS
# ================================================================

BASE_DIR = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"

DATASET_ROOT = os.path.join(
    BASE_DIR,
    "datasets",
    "restrictive",
    "bracets_ild_v2"
)

FEATURE_ROOT = os.path.join(
    DATASET_ROOT,
    "logmel_features"
)

MANIFEST_PATH = os.path.join(
    DATASET_ROOT,
    "bracets_ild_v2_logmel_manifest.csv"
)

FOLDS_PATH = os.path.join(
    DATASET_ROOT,
    "bracets_ild_v2_subject_folds.csv"
)

RESULT_ROOT = os.path.join(
    BASE_DIR,
    "results",
    "Restrictive",
    "BRACETS_ILD",
    "SVM"
)

os.makedirs(RESULT_ROOT, exist_ok=True)


# ================================================================
# SVM SETTINGS
# ================================================================

RANDOM_STATE = 42

SVM_C = 1.0
SVM_GAMMA = "scale"


# ================================================================
# HEADER
# ================================================================

print("=" * 80)
print("BRACETS ILD — MEMORY-SAFE SVM")
print("=" * 80)

print()
print("Dataset Root :", DATASET_ROOT)
print("Feature Root :", FEATURE_ROOT)
print("Manifest     :", MANIFEST_PATH)
print("Folds        :", FOLDS_PATH)


# ================================================================
# LOAD MANIFEST
# ================================================================

manifest = pd.read_csv(MANIFEST_PATH)
folds = pd.read_csv(FOLDS_PATH)

manifest["subject_id"] = (
    manifest["subject_id"]
    .astype(str)
    .str.zfill(2)
)

folds["SubjectID"] = (
    folds["SubjectID"]
    .astype(str)
    .str.zfill(2)
)


print()
print("=" * 80)
print("DATASET")
print("=" * 80)

print()
print("Total LungBeats:", len(manifest))
print("Subjects:", manifest["subject_id"].nunique())

print()
print(manifest["diagnosis"].value_counts())


# ================================================================
# FIND FEATURE PATH
# ================================================================

def find_feature_path(row):

    # ------------------------------------------------------------
    # Direct path columns
    # ------------------------------------------------------------

    for col in [
        "feature_path",
        "logmel_path",
        "npy_path",
        "path",
        "file_path",
        "filepath"
    ]:

        if col in row.index:

            value = str(row[col])

            if value.endswith(".npy"):

                if os.path.isabs(value):
                    if os.path.exists(value):
                        return value

                candidate = os.path.join(
                    FEATURE_ROOT,
                    value
                )

                if os.path.exists(candidate):
                    return candidate


    # ------------------------------------------------------------
    # Filename
    # ------------------------------------------------------------

    for col in [
        "filename",
        "file_name",
        "lungbeat_file",
        "lungbeat_filename"
    ]:

        if col in row.index:

            filename = str(row[col])

            if not filename.endswith(".npy"):
                filename += ".npy"

            subject = str(
                row["subject_id"]
            ).zfill(2)

            subject_root = os.path.join(
                FEATURE_ROOT,
                subject
            )

            if os.path.exists(subject_root):

                for root, dirs, files in os.walk(
                    subject_root
                ):

                    if filename in files:

                        return os.path.join(
                            root,
                            filename
                        )


    # ------------------------------------------------------------
    # Search all columns for npy basename
    # ------------------------------------------------------------

    for col in row.index:

        value = str(row[col])

        if value.endswith(".npy"):

            basename = os.path.basename(value)

            subject = str(
                row["subject_id"]
            ).zfill(2)

            subject_root = os.path.join(
                FEATURE_ROOT,
                subject
            )

            if os.path.exists(subject_root):

                for root, dirs, files in os.walk(
                    subject_root
                ):

                    if basename in files:

                        return os.path.join(
                            root,
                            basename
                        )

    return None


print()
print("Resolving feature paths...")

manifest["feature_path"] = manifest.apply(
    find_feature_path,
    axis=1
)

missing = manifest["feature_path"].isna().sum()

print(
    "Resolved:",
    len(manifest) - missing
)

print(
    "Missing:",
    missing
)

if missing > 0:

    print(
        manifest[
            manifest["feature_path"].isna()
        ].head(20)
    )

    raise RuntimeError(
        "Some .npy features could not be located."
    )


# ================================================================
# FEATURE LOADING
# ================================================================

def load_feature(path):

    x = np.load(
        path,
        allow_pickle=False
    )

    x = np.asarray(
        x,
        dtype=np.float32
    )

    x = np.squeeze(x)

    return x.reshape(-1)


# ================================================================
# FEATURE CHECK
# ================================================================

sample_feature = load_feature(
    manifest.iloc[0]["feature_path"]
)

FEATURE_DIM = sample_feature.shape[0]

print()
print("=" * 80)
print("FEATURE CHECK")
print("=" * 80)

print()
print("Feature dimension:", FEATURE_DIM)

print(
    "Example:",
    manifest.iloc[0]["feature_path"]
)


# ================================================================
# SUBJECT LABELS
# ================================================================

subject_label_map = (
    manifest
    .groupby("subject_id")["label"]
    .first()
    .to_dict()
)


# ================================================================
# IMPORTANT:
# AGGREGATE LUNGBEATS BY SUBJECT
#
# This avoids training SVM on 44,000 highly correlated
# LungBeat samples.
#
# Each subject becomes ONE feature vector:
#
# mean Log-Mel representation across all LungBeats.
# ================================================================

def build_subject_features(
    selected_subjects
):

    selected_subjects = set(
        str(x).zfill(2)
        for x in selected_subjects
    )

    selected = manifest[
        manifest["subject_id"].isin(
            selected_subjects
        )
    ]

    subject_vectors = []
    subject_ids = []

    print()

    for subject_id, group in selected.groupby(
        "subject_id"
    ):

        print(
            f"  Subject {subject_id}: "
            f"{len(group)} LungBeats"
        )

        accumulator = np.zeros(
            FEATURE_DIM,
            dtype=np.float64
        )

        count = 0

        for path in group["feature_path"]:

            feature = load_feature(path)

            accumulator += feature

            count += 1

        mean_feature = (
            accumulator / count
        )

        subject_vectors.append(
            mean_feature.astype(
                np.float32
            )
        )

        subject_ids.append(
            subject_id
        )

    X_subject = np.vstack(
        subject_vectors
    )

    y_subject = np.array(
        [
            subject_label_map[s]
            for s in subject_ids
        ],
        dtype=np.int64
    )

    return (
        X_subject,
        y_subject,
        subject_ids
    )


# ================================================================
# METRICS
# ================================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_prob
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    try:

        roc_auc = roc_auc_score(
            y_true,
            y_prob
        )

    except Exception:

        roc_auc = np.nan

    return {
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

        "sensitivity_recall":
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
            roc_auc,

        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


# ================================================================
# POOLED OOF RESULTS
# ================================================================

all_predictions = []
fold_results = []


# ================================================================
# 5-FOLD SUBJECT-LEVEL EVALUATION
# ================================================================

for fold in range(1, 6):

    print()
    print("=" * 80)
    print(
        f"BRACETS SVM — TEST FOLD {fold}"
    )
    print("=" * 80)

    fold_column = f"Fold{fold}"

    train_subjects = (
        folds.loc[
            folds[fold_column] == "Train",
            "SubjectID"
        ]
        .astype(str)
        .str.zfill(2)
        .tolist()
    )

    test_subjects = (
        folds.loc[
            folds[fold_column] == "Test",
            "SubjectID"
        ]
        .astype(str)
        .str.zfill(2)
        .tolist()
    )

    print()
    print(
        "Train subjects:",
        len(train_subjects)
    )

    print(
        "Test subjects :",
        len(test_subjects)
    )


    # ============================================================
    # BUILD SUBJECT FEATURES
    # ============================================================

    print()
    print("Building TRAIN subject features...")

    X_train, y_train, train_ids = (
        build_subject_features(
            train_subjects
        )
    )

    print()
    print(
        "TRAIN matrix:",
        X_train.shape
    )


    print()
    print("Building TEST subject features...")

    X_test, y_test, test_ids = (
        build_subject_features(
            test_subjects
        )
    )

    print()
    print(
        "TEST matrix:",
        X_test.shape
    )


    # ============================================================
    # SVM
    # ============================================================

    print()
    print("Training RBF SVM...")

    model = Pipeline(
        [
            (
                "scaler",
                StandardScaler()
            ),

            (
                "svm",
                SVC(
                    kernel="rbf",
                    C=SVM_C,
                    gamma=SVM_GAMMA,
                    class_weight="balanced",
                    probability=True,
                    random_state=RANDOM_STATE
                )
            )
        ]
    )

    model.fit(
        X_train,
        y_train
    )

    print("SVM training completed.")


    # ============================================================
    # TEST
    # ============================================================

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)


    # ============================================================
    # METRICS
    # ============================================================

    metrics = calculate_metrics(
        y_test,
        predictions,
        probabilities
    )

    metrics["fold"] = fold
    metrics["subjects"] = len(test_ids)

    fold_results.append(
        metrics
    )


    # ============================================================
    # SAVE SUBJECT PREDICTIONS
    # ============================================================

    for i, subject_id in enumerate(
        test_ids
    ):

        all_predictions.append(
            {
                "fold": fold,
                "subject_id": subject_id,
                "true_label":
                    int(y_test[i]),
                "predicted_probability_ILD":
                    float(probabilities[i]),
                "predicted_label":
                    int(predictions[i])
            }
        )


    # ============================================================
    # DISPLAY
    # ============================================================

    print()
    print("SUBJECT-LEVEL RESULTS")
    print()

    print(
        f"accuracy                : "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"balanced_accuracy       : "
        f"{metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"precision               : "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"sensitivity_recall      : "
        f"{metrics['sensitivity_recall']:.4f}"
    )

    print(
        f"specificity             : "
        f"{metrics['specificity']:.4f}"
    )

    print(
        f"f1                      : "
        f"{metrics['f1']:.4f}"
    )

    print(
        f"mcc                     : "
        f"{metrics['mcc']:.4f}"
    )

    print(
        f"kappa                   : "
        f"{metrics['kappa']:.4f}"
    )

    print(
        f"roc_auc                 : "
        f"{metrics['roc_auc']:.4f}"
    )

    print()
    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )
    )


# ================================================================
# FINAL POOLED OOF
# ================================================================

print()
print("=" * 80)
print("FINAL SVM — POOLED SUBJECT-LEVEL OOF RESULTS")
print("=" * 80)

prediction_df = pd.DataFrame(
    all_predictions
)

y_true = prediction_df[
    "true_label"
].values

y_pred = prediction_df[
    "predicted_label"
].values

y_prob = prediction_df[
    "predicted_probability_ILD"
].values


final_metrics = calculate_metrics(
    y_true,
    y_pred,
    y_prob
)

print()
print(
    "Subjects:",
    len(prediction_df)
)

print(
    f"accuracy                 : "
    f"{final_metrics['accuracy']:.4f}"
)

print(
    f"balanced_accuracy        : "
    f"{final_metrics['balanced_accuracy']:.4f}"
)

print(
    f"precision                : "
    f"{final_metrics['precision']:.4f}"
)

print(
    f"sensitivity_recall       : "
    f"{final_metrics['sensitivity_recall']:.4f}"
)

print(
    f"specificity              : "
    f"{final_metrics['specificity']:.4f}"
)

print(
    f"f1                       : "
    f"{final_metrics['f1']:.4f}"
)

print(
    f"mcc                      : "
    f"{final_metrics['mcc']:.4f}"
)

print(
    f"kappa                    : "
    f"{final_metrics['kappa']:.4f}"
)

print(
    f"roc_auc                  : "
    f"{final_metrics['roc_auc']:.4f}"
)

print()
print("Confusion Matrix:")

print(
    confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )
)


# ================================================================
# SAVE
# ================================================================

prediction_path = os.path.join(
    RESULT_ROOT,
    "svm_all_subjects_out_of_fold_predictions.csv"
)

fold_path = os.path.join(
    RESULT_ROOT,
    "svm_fold_subject_metrics.csv"
)

final_path = os.path.join(
    RESULT_ROOT,
    "svm_final_pooled_subject_metrics.csv"
)

comparison_path = os.path.join(
    RESULT_ROOT,
    "svm_comparison_row.csv"
)


prediction_df.to_csv(
    prediction_path,
    index=False
)

pd.DataFrame(
    fold_results
).to_csv(
    fold_path,
    index=False
)

pd.DataFrame(
    [final_metrics]
).to_csv(
    final_path,
    index=False
)


comparison_row = {
    "model": "SVM",
    "accuracy":
        final_metrics["accuracy"],
    "balanced_accuracy":
        final_metrics["balanced_accuracy"],
    "precision":
        final_metrics["precision"],
    "sensitivity_recall":
        final_metrics["sensitivity_recall"],
    "specificity":
        final_metrics["specificity"],
    "f1":
        final_metrics["f1"],
    "mcc":
        final_metrics["mcc"],
    "kappa":
        final_metrics["kappa"],
    "roc_auc":
        final_metrics["roc_auc"]
}

pd.DataFrame(
    [comparison_row]
).to_csv(
    comparison_path,
    index=False
)


# ================================================================
# DONE
# ================================================================

print()
print("=" * 80)
print("RESULTS SAVED")
print("=" * 80)

print()
print(prediction_path)
print(fold_path)
print(final_path)
print(comparison_path)

print()
print("=" * 80)
print("BRACETS SVM COMPLETED")
print("=" * 80)