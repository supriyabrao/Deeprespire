import os
import pandas as pd
import numpy as np

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# ============================================================
# INFECTIOUS DISEASE - SVM EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("INFECTIOUS DISEASE - SVM MODEL EVALUATION")
print("=" * 60)

# ============================================================
# PATHS
# ============================================================

TRAIN = r"D:\infectious\svm\train_svm_features.csv"
TEST  = r"D:\infectious\svm\test_svm_features.csv"

RESULT_DIR = r"D:\infectious\svm\evaluation_results"

os.makedirs(RESULT_DIR, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading datasets...")

train_df = pd.read_csv(TRAIN)
test_df = pd.read_csv(TEST)

# ============================================================
# FEATURE COLUMNS
# ============================================================

feature_cols = [
    col for col in train_df.columns
    if col.startswith("feature_")
]

print("\nFeature count:", len(feature_cols))

X_train = train_df[feature_cols].values
y_train = train_df["label"].values

X_test = test_df[feature_cols].values
y_test = test_df["label"].values

print("\n========================================")
print("TEST DATA")
print("========================================")

print("Train samples:", len(train_df))
print("Test samples :", len(test_df))

print("\nTest class distribution:")
print(test_df["disease"].value_counts())

# ============================================================
# CLASS NAMES
# ============================================================

class_names = [
    "Healthy",
    "Pneumonia",
    "COVID-19"
]

labels = [0, 1, 2]

# ============================================================
# RECREATE EXACT SVM
# ============================================================

print("\n========================================")
print("SVM MODEL")
print("========================================")

model = Pipeline([

    (
        "scaler",
        StandardScaler()
    ),

    (
        "svm",
        SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            class_weight="balanced",
            random_state=42,
            probability=True
        )
    )
])

print("Kernel          : RBF")
print("C               : 10")
print("Gamma           : scale")
print("Class weighting : balanced")
print("Probability     : enabled")

# ============================================================
# TRAIN
# ============================================================

print("\n========================================")
print("RETRAINING IDENTICAL SVM")
print("========================================")

model.fit(
    X_train,
    y_train
)

print("Training complete.")

# ============================================================
# TEST PREDICTION
# ============================================================

print("\nGenerating test predictions...")

test_pred = model.predict(X_test)

# Probability scores
test_prob = model.predict_proba(X_test)

# ============================================================
# BASIC METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    test_pred
)

macro_precision = precision_score(
    y_test,
    test_pred,
    labels=labels,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_test,
    test_pred,
    labels=labels,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    test_pred,
    labels=labels,
    average="macro",
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    y_test,
    test_pred
)

weighted_precision = precision_score(
    y_test,
    test_pred,
    labels=labels,
    average="weighted",
    zero_division=0
)

weighted_recall = recall_score(
    y_test,
    test_pred,
    labels=labels,
    average="weighted",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    test_pred,
    labels=labels,
    average="weighted",
    zero_division=0
)

# ============================================================
# ROC-AUC
# ============================================================

try:

    macro_auc = roc_auc_score(
        y_test,
        test_prob,
        multi_class="ovr",
        average="macro",
        labels=labels
    )

    weighted_auc = roc_auc_score(
        y_test,
        test_prob,
        multi_class="ovr",
        average="weighted",
        labels=labels
    )

except Exception as e:

    print("\nROC-AUC calculation failed:")
    print(e)

    macro_auc = np.nan
    weighted_auc = np.nan

# ============================================================
# FINAL RESULTS
# ============================================================

print("\n========================================")
print("FINAL SVM TEST EVALUATION")
print("========================================")

print(f"Accuracy            : {accuracy:.4f}")
print(f"Macro Precision     : {macro_precision:.4f}")
print(f"Macro Recall        : {macro_recall:.4f}")
print(f"Macro F1            : {macro_f1:.4f}")
print(f"Balanced Accuracy   : {balanced_acc:.4f}")
print(f"Weighted Precision  : {weighted_precision:.4f}")
print(f"Weighted Recall     : {weighted_recall:.4f}")
print(f"Weighted F1         : {weighted_f1:.4f}")
print(f"Macro ROC-AUC       : {macro_auc:.4f}")
print(f"Weighted ROC-AUC    : {weighted_auc:.4f}")

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n========================================")
print("CLASSIFICATION REPORT")
print("========================================\n")

report_dict = classification_report(
    y_test,
    test_pred,
    labels=labels,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_text = classification_report(
    y_test,
    test_pred,
    labels=labels,
    target_names=class_names,
    zero_division=0
)

print(report_text)

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    test_pred,
    labels=labels
)

print("\n========================================")
print("CONFUSION MATRIX")
print("========================================")

print(cm)

# ============================================================
# PER-CLASS METRICS
# ============================================================

per_class_rows = []

total = cm.sum()

for i, class_name in enumerate(class_names):

    TP = cm[i, i]

    FN = cm[i, :].sum() - TP

    FP = cm[:, i].sum() - TP

    TN = total - (TP + FN + FP)

    sensitivity = (
        TP / (TP + FN)
        if (TP + FN) > 0
        else 0
    )

    specificity = (
        TN / (TN + FP)
        if (TN + FP) > 0
        else 0
    )

    ppv = (
        TP / (TP + FP)
        if (TP + FP) > 0
        else 0
    )

    npv = (
        TN / (TN + FN)
        if (TN + FN) > 0
        else 0
    )

    per_class_rows.append({

        "Class": class_name,

        "Support": int(cm[i, :].sum()),

        "Sensitivity_Recall": sensitivity,

        "Specificity": specificity,

        "PPV_Precision": ppv,

        "NPV": npv
    })

per_class_df = pd.DataFrame(
    per_class_rows
)

print("\n========================================")
print("PER-CLASS EVALUATION")
print("========================================")

print(
    per_class_df.to_string(
        index=False
    )
)

# ============================================================
# PER-CLASS ROC-AUC
# ============================================================

roc_rows = []

for i, class_name in enumerate(class_names):

    binary_true = (
        y_test == i
    ).astype(int)

    try:

        auc = roc_auc_score(
            binary_true,
            test_prob[:, i]
        )

    except Exception:

        auc = np.nan

    roc_rows.append({

        "Class": class_name,

        "ROC_AUC": auc
    })

roc_df = pd.DataFrame(
    roc_rows
)

print("\n========================================")
print("ROC-AUC")
print("========================================")

print(
    roc_df.to_string(
        index=False
    )
)

# ============================================================
# SAVE SUMMARY METRICS
# ============================================================

metrics_df = pd.DataFrame({

    "Metric": [

        "Accuracy",

        "Macro Precision",

        "Macro Recall",

        "Macro F1",

        "Balanced Accuracy",

        "Weighted Precision",

        "Weighted Recall",

        "Weighted F1",

        "Macro ROC-AUC",

        "Weighted ROC-AUC"
    ],

    "Value": [

        accuracy,

        macro_precision,

        macro_recall,

        macro_f1,

        balanced_acc,

        weighted_precision,

        weighted_recall,

        weighted_f1,

        macro_auc,

        weighted_auc
    ]
})

metrics_path = os.path.join(
    RESULT_DIR,
    "infectious_svm_evaluation_metrics.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)

# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

classification_df = pd.DataFrame(
    report_dict
).transpose()

classification_path = os.path.join(
    RESULT_DIR,
    "infectious_svm_classification_report.csv"
)

classification_df.to_csv(
    classification_path
)

# ============================================================
# SAVE PER-CLASS METRICS
# ============================================================

per_class_path = os.path.join(
    RESULT_DIR,
    "infectious_svm_per_class_metrics.csv"
)

per_class_df.to_csv(
    per_class_path,
    index=False
)

# ============================================================
# SAVE ROC-AUC
# ============================================================

roc_path = os.path.join(
    RESULT_DIR,
    "infectious_svm_roc_auc.csv"
)

roc_df.to_csv(
    roc_path,
    index=False
)

# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

cm_df = pd.DataFrame(

    cm,

    index=[
        "Actual_Healthy",
        "Actual_Pneumonia",
        "Actual_COVID-19"
    ],

    columns=[
        "Predicted_Healthy",
        "Predicted_Pneumonia",
        "Predicted_COVID-19"
    ]
)

cm_path = os.path.join(
    RESULT_DIR,
    "infectious_svm_confusion_matrix.csv"
)

cm_df.to_csv(
    cm_path
)

# ============================================================
# NORMALIZED CONFUSION MATRIX
# ============================================================

cm_normalized = (
    cm.astype(float)
    / cm.sum(
        axis=1,
        keepdims=True
    )
)

cm_normalized = np.nan_to_num(
    cm_normalized
)

cm_norm_df = pd.DataFrame(

    cm_normalized,

    index=[
        "Actual_Healthy",
        "Actual_Pneumonia",
        "Actual_COVID-19"
    ],

    columns=[
        "Predicted_Healthy",
        "Predicted_Pneumonia",
        "Predicted_COVID-19"
    ]
)

cm_norm_path = os.path.join(
    RESULT_DIR,
    "infectious_svm_normalized_confusion_matrix.csv"
)

cm_norm_df.to_csv(
    cm_norm_path
)

# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_df = test_df.copy()

prediction_df[
    "predicted_label"
] = test_pred

prediction_df[
    "predicted_disease"
] = [
    class_names[int(x)]
    for x in test_pred
]

for i, class_name in enumerate(class_names):

    prediction_df[
        f"prob_{class_name}"
    ] = test_prob[:, i]

prediction_path = os.path.join(
    RESULT_DIR,
    "infectious_svm_evaluation_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)

# ============================================================
# SAVE MODEL
# ============================================================

import joblib

model_path = os.path.join(
    RESULT_DIR,
    "infectious_svm_model.joblib"
)

joblib.dump(
    model,
    model_path
)

# ============================================================
# FINAL
# ============================================================

print("\n========================================")
print("INFECTIOUS SVM EVALUATION COMPLETE")
print("========================================")

print("\nResults saved to:")
print(RESULT_DIR)

print("\nFiles:")
print(metrics_path)
print(classification_path)
print(per_class_path)
print(roc_path)
print(cm_path)
print(cm_norm_path)
print(prediction_path)
print(model_path)

print("\n========================================")