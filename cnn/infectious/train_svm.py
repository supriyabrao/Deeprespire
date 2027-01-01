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
    classification_report,
    confusion_matrix
)


# ============================================================
# INFECTIOUS DISEASE SVM
# ============================================================

print("\n========================================")
print("INFECTIOUS DISEASE SVM")
print("========================================")


# ============================================================
# PATHS
# ============================================================

TRAIN = r"D:\infectious\svm\train_svm_features.csv"
VAL   = r"D:\infectious\svm\val_svm_features.csv"
TEST  = r"D:\infectious\svm\test_svm_features.csv"

MODEL_DIR = r"D:\infectious\svm"

os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

train_df = pd.read_csv(TRAIN)
val_df   = pd.read_csv(VAL)
test_df  = pd.read_csv(TEST)


# ============================================================
# IDENTIFY FEATURE COLUMNS
# ============================================================

feature_cols = [
    col for col in train_df.columns
    if col.startswith("feature_")
]

print("\nFeature count:", len(feature_cols))


# ============================================================
# CREATE X AND Y
# ============================================================

X_train = train_df[feature_cols].values
y_train = train_df["label"].values

X_val = val_df[feature_cols].values
y_val = val_df["label"].values

X_test = test_df[feature_cols].values
y_test = test_df["label"].values


# ============================================================
# DATASET INFORMATION
# ============================================================

print("\nDataset sizes:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

print("\nTraining class distribution:")
print(train_df["disease"].value_counts())


# ============================================================
# SVM MODEL
# ============================================================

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
            random_state=42
        )
    )

])


# ============================================================
# TRAIN
# ============================================================

print("\n========================================")
print("TRAINING SVM")
print("========================================")

model.fit(
    X_train,
    y_train
)

print("Training complete.")


# ============================================================
# VALIDATION PREDICTION
# ============================================================

val_pred = model.predict(X_val)


# ============================================================
# VALIDATION METRICS
# ============================================================

val_accuracy = accuracy_score(
    y_val,
    val_pred
)

val_precision = precision_score(
    y_val,
    val_pred,
    average="macro",
    zero_division=0
)

val_recall = recall_score(
    y_val,
    val_pred,
    average="macro",
    zero_division=0
)

val_f1 = f1_score(
    y_val,
    val_pred,
    average="macro",
    zero_division=0
)


# ============================================================
# VALIDATION RESULTS
# ============================================================

print("\n========================================")
print("VALIDATION RESULTS")
print("========================================")

print(f"Accuracy    : {val_accuracy:.4f}")
print(f"Precision   : {val_precision:.4f}")
print(f"Recall      : {val_recall:.4f}")
print(f"Macro F1    : {val_f1:.4f}")


# ============================================================
# TEST PREDICTION
# ============================================================

test_pred = model.predict(X_test)


# ============================================================
# TEST METRICS
# ============================================================

test_accuracy = accuracy_score(
    y_test,
    test_pred
)

test_precision = precision_score(
    y_test,
    test_pred,
    average="macro",
    zero_division=0
)

test_recall = recall_score(
    y_test,
    test_pred,
    average="macro",
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    test_pred,
    average="macro",
    zero_division=0
)


# ============================================================
# FINAL TEST RESULTS
# ============================================================

print("\n========================================")
print("FINAL TEST RESULTS")
print("========================================")

print(f"Accuracy    : {test_accuracy:.4f}")
print(f"Precision   : {test_precision:.4f}")
print(f"Recall      : {test_recall:.4f}")
print(f"Macro F1    : {test_f1:.4f}")


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

class_names = [
    "Healthy",
    "Pneumonia",
    "COVID-19"
]

print("\n========================================")
print("CLASSIFICATION REPORT")
print("========================================\n")

print(
    classification_report(
        y_test,
        test_pred,
        labels=[0, 1, 2],
        target_names=class_names,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    test_pred,
    labels=[0, 1, 2]
)

print("\n========================================")
print("CONFUSION MATRIX")
print("========================================")

print(cm)


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

# IMPORTANT:
# The feature CSV does not contain audio_path or
# spectrogram_path, so we save the complete test feature
# dataframe and append predictions.

result_df = test_df.copy()

result_df["predicted_label"] = test_pred

result_df["predicted_disease"] = [
    class_names[int(label)]
    for label in test_pred
]


# ============================================================
# SAVE PREDICTIONS
# ============================================================

result_path = os.path.join(
    MODEL_DIR,
    "svm_test_predictions.csv"
)

result_df.to_csv(
    result_path,
    index=False
)


print("\n========================================")
print("PREDICTIONS SAVED")
print("========================================")

print(result_path)


# ============================================================
# SAVE METRICS
# ============================================================

metrics_df = pd.DataFrame({
    
    "Metric": [
        "Validation Accuracy",
        "Validation Precision",
        "Validation Recall",
        "Validation Macro F1",
        "Test Accuracy",
        "Test Precision",
        "Test Recall",
        "Test Macro F1"
    ],

    "Value": [
        val_accuracy,
        val_precision,
        val_recall,
        val_f1,
        test_accuracy,
        test_precision,
        test_recall,
        test_f1
    ]
})


metrics_path = os.path.join(
    MODEL_DIR,
    "svm_metrics.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)


print("\nMetrics saved:")
print(metrics_path)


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
    MODEL_DIR,
    "svm_confusion_matrix.csv"
)

cm_df.to_csv(
    cm_path
)


print("\nConfusion matrix saved:")
print(cm_path)


# ============================================================
# FINAL
# ============================================================

print("\n========================================")
print("SVM COMPLETE")
print("========================================")

print("\nFinal Test Performance:")
print(f"Accuracy    : {test_accuracy:.4f}")
print(f"Precision   : {test_precision:.4f}")
print(f"Recall      : {test_recall:.4f}")
print(f"Macro F1    : {test_f1:.4f}")

print("\n========================================")