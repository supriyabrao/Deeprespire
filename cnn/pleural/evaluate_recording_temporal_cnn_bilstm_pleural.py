# ================================================================
# PLEURAL RECORDING-LEVEL TEMPORAL CNN-BiLSTM
# FINAL UNTOUCHED TEST EVALUATION
# ================================================================

import os
import time
import random
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    cohen_kappa_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")


# ================================================================
# REPRODUCIBILITY
# ================================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ================================================================
# PATHS
# ================================================================

PROJECT_ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"

DATASET_ROOT = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "pleural"
)

FEATURE_ROOT = os.path.join(
    DATASET_ROOT,
    "logmel_features"
)

TEST_CSV = os.path.join(
    DATASET_ROOT,
    "test_logmel_manifest.csv"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "pleural",
    "recording_temporal_cnn_bilstm",
    "best_recording_temporal_cnn_bilstm_pleural.pth"
)

RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "results",
    "Pleural",
    "Recording_Temporal_CNN_BiLSTM"
)

os.makedirs(RESULT_ROOT, exist_ok=True)


# ================================================================
# DEVICE
# ================================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device :", DEVICE)
print()


# ================================================================
# BASIC CHECKS
# ================================================================

print("=" * 70)
print("PLEURAL RECORDING-LEVEL TEMPORAL CNN-BiLSTM")
print("FINAL UNTOUCHED TEST EVALUATION")
print("=" * 70)
print()

print("Project Root :")
print(PROJECT_ROOT)
print()

print("Dataset Root :")
print(DATASET_ROOT)
print()

print("Feature Root :")
print(FEATURE_ROOT)
print()

print("Test CSV:")
print(TEST_CSV)
print("Exists :", os.path.exists(TEST_CSV))
print()

print("Model:")
print(MODEL_PATH)
print("Exists :", os.path.exists(MODEL_PATH))
print()


if not os.path.exists(TEST_CSV):
    raise FileNotFoundError(
        f"Test CSV not found:\n{TEST_CSV}"
    )

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )


# ================================================================
# LOAD TEST MANIFEST
# ================================================================

df = pd.read_csv(TEST_CSV)

required_columns = [
    "feature_path",
    "target",
    "recording_id",
    "segment_index",
]

missing_columns = [
    c for c in required_columns
    if c not in df.columns
]

if missing_columns:
    raise ValueError(
        "Missing required columns:\n"
        + "\n".join(missing_columns)
    )


print("Testing LungBeats :", len(df))
print()

print("Test Distribution:")
print(df["target"].value_counts())
print()


# ================================================================
# RECORDING CONSISTENCY CHECK
# ================================================================

recording_label_counts = (
    df.groupby("recording_id")["target"]
    .nunique()
)

inconsistent = recording_label_counts[
    recording_label_counts > 1
]

if len(inconsistent) > 0:
    print("WARNING:")
    print("Recordings with inconsistent labels:")
    print(inconsistent)
    raise ValueError(
        "Recording-level label inconsistency detected."
    )

print("Recording Label Consistency : VERIFIED")
print()


# ================================================================
# FEATURE PATH RESOLUTION
# ================================================================

def resolve_feature_path(row):

    feature_path = str(row["feature_path"])

    candidates = []

    # Direct path
    candidates.append(feature_path)

    # Relative to project root
    candidates.append(
        os.path.join(
            PROJECT_ROOT,
            feature_path
        )
    )

    # Relative to feature root
    candidates.append(
        os.path.join(
            FEATURE_ROOT,
            feature_path
        )
    )

    # Basename
    candidates.append(
        os.path.join(
            FEATURE_ROOT,
            os.path.basename(feature_path)
        )
    )

    for path in candidates:

        path = os.path.normpath(path)

        if os.path.isfile(path):
            return path

    raise FileNotFoundError(
        "Feature file not found.\n"
        f"Original path: {feature_path}\n"
        f"Recording: {row['recording_id']}"
    )


# ================================================================
# FEATURE LOADING
# ================================================================

def load_feature(row):

    path = resolve_feature_path(row)

    feature = np.load(path)

    feature = np.asarray(
        feature,
        dtype=np.float32
    )

    if feature.ndim != 2:
        raise ValueError(
            f"Invalid feature shape {feature.shape}:\n{path}"
        )

    # Expected Log-Mel shape
    if feature.shape != (128, 63):

        # Try squeeze
        feature = np.squeeze(feature)

    if feature.shape != (128, 63):
        raise ValueError(
            f"Unexpected feature shape "
            f"{feature.shape}\n"
            f"Expected (128, 63)\n"
            f"File: {path}"
        )

    return feature


# ================================================================
# RECORDING DATASET
# ================================================================

class RecordingDataset:

    def __init__(self, dataframe):

        self.groups = []

        grouped = dataframe.groupby(
            "recording_id",
            sort=False
        )

        for recording_id, group in grouped:

            group = group.sort_values(
                "segment_index"
            )

            labels = group["target"].values

            if len(np.unique(labels)) != 1:
                raise ValueError(
                    f"Inconsistent labels in recording "
                    f"{recording_id}"
                )

            label = labels[0]

            self.groups.append({
                "recording_id": recording_id,
                "label": label,
                "rows": group.copy()
            })

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):

        item = self.groups[index]

        features = []

        for _, row in item["rows"].iterrows():

            feature = load_feature(row)

            features.append(feature)

        features = np.stack(
            features,
            axis=0
        )

        return (
            features,
            item["label"],
            item["recording_id"],
            item["rows"]
        )


# ================================================================
# COLLATE FUNCTION
# ================================================================

def collate_recordings(batch):

    features = []
    labels = []
    recording_ids = []
    metadata = []

    lengths = []

    for item in batch:

        x, label, recording_id, rows = item

        features.append(x)
        labels.append(label)
        recording_ids.append(recording_id)
        metadata.append(rows)

        lengths.append(len(x))

    max_length = max(lengths)

    padded = np.zeros(
        (
            len(features),
            max_length,
            128,
            63
        ),
        dtype=np.float32
    )

    mask = np.zeros(
        (
            len(features),
            max_length
        ),
        dtype=np.bool_
    )

    for i, x in enumerate(features):

        length = len(x)

        padded[
            i,
            :length
        ] = x

        mask[
            i,
            :length
        ] = True

    padded = torch.tensor(
        padded,
        dtype=torch.float32
    )

    mask = torch.tensor(
        mask,
        dtype=torch.bool
    )

    return (
        padded,
        mask,
        labels,
        recording_ids,
        metadata
    )


# ================================================================
# CNN LUNGBEAT ENCODER
# ================================================================

class LungBeatCNNEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.cnn = nn.Sequential(

            nn.Conv2d(
                1,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),
        )

        self.pool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        self.projection = nn.Linear(
            128,
            256
        )

    def forward(self, x):

        x = self.cnn(x)

        x = self.pool(x)

        x = x.flatten(1)

        x = self.projection(x)

        return x


# ================================================================
# TEMPORAL ATTENTION
# ================================================================

class TemporalAttention(nn.Module):

    def __init__(
        self,
        input_dim=256,
        hidden_dim=128
    ):

        super().__init__()

        self.attention = nn.Sequential(

            nn.Linear(
                input_dim,
                hidden_dim
            ),

            nn.Tanh(),

            nn.Linear(
                hidden_dim,
                1
            )
        )

    def forward(
        self,
        x,
        mask
    ):

        scores = self.attention(x)

        scores = scores.squeeze(-1)

        scores = scores.masked_fill(
            ~mask,
            -1e9
        )

        weights = torch.softmax(
            scores,
            dim=1
        )

        context = torch.sum(
            x * weights.unsqueeze(-1),
            dim=1
        )

        return context, weights


# ================================================================
# RECORDING TEMPORAL CNN-BiLSTM
# ================================================================

class RecordingTemporalCNNBiLSTM(nn.Module):

    def __init__(
        self,
        num_classes=2
    ):

        super().__init__()

        self.encoder = LungBeatCNNEncoder()

        self.bilstm = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.3,
            bidirectional=True
        )

        self.attention = TemporalAttention(
            input_dim=256,
            hidden_dim=128
        )

        self.dropout = nn.Dropout(0.4)

        self.classifier = nn.Linear(
            256,
            num_classes
        )

    def forward(
        self,
        x,
        mask
    ):

        batch_size = x.shape[0]

        sequence_length = x.shape[1]

        x = x.view(
            batch_size * sequence_length,
            1,
            128,
            63
        )

        encoded = self.encoder(x)

        encoded = encoded.view(
            batch_size,
            sequence_length,
            256
        )

        lstm_out, _ = self.bilstm(
            encoded
        )

        context, attention_weights = (
            self.attention(
                lstm_out,
                mask
            )
        )

        context = self.dropout(
            context
        )

        logits = self.classifier(
            context
        )

        return logits, attention_weights


# ================================================================
# LOAD DATASET
# ================================================================

print("=" * 70)
print("BUILDING RECORDING-LEVEL TEST DATASET")
print("=" * 70)
print()

test_dataset = RecordingDataset(df)

print(
    "Unique Test Recordings :",
    len(test_dataset)
)

print()

sequence_lengths = [
    len(item["rows"])
    for item in test_dataset.groups
]

print("Test LungBeat Sequence Statistics:")
print(
    "Minimum :",
    min(sequence_lengths)
)

print(
    "Maximum :",
    max(sequence_lengths)
)

print(
    "Mean    :",
    f"{np.mean(sequence_lengths):.2f}"
)

print(
    "Median  :",
    f"{np.median(sequence_lengths):.2f}"
)

print()


# ================================================================
# VERIFY EXPECTED TEST RECORDING COUNT
# ================================================================

if len(test_dataset) != 30:

    print(
        "WARNING: Expected 30 test recordings, "
        f"found {len(test_dataset)}."
    )

else:

    print(
        "TEST RECORDING COUNT VERIFIED : 30"
    )

print()


# ================================================================
# LOAD MODEL
# ================================================================

print("=" * 70)
print("LOADING FINAL TEMPORAL MODEL")
print("=" * 70)
print()

model = RecordingTemporalCNNBiLSTM(
    num_classes=2
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

if isinstance(checkpoint, dict):

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint[
            "model_state_dict"
        ]

    elif "state_dict" in checkpoint:

        state_dict = checkpoint[
            "state_dict"
        ]

    else:

        state_dict = checkpoint

else:

    state_dict = checkpoint


model.load_state_dict(
    state_dict
)

model.to(DEVICE)

model.eval()

print(
    "Model Loaded Successfully"
)

print()


# ================================================================
# TEST INFERENCE
# ================================================================

print("=" * 70)
print("RUNNING RECORDING-LEVEL TEST INFERENCE")
print("=" * 70)
print()

all_true = []
all_pred = []
all_prob = []

recording_results = []

start_time = time.time()


with torch.no_grad():

    for index in range(
        len(test_dataset)
    ):

        (
            features,
            label,
            recording_id,
            rows
        ) = test_dataset[index]

        sequence_length = features.shape[0]

        x = torch.tensor(
            features,
            dtype=torch.float32
        ).unsqueeze(0)

        mask = torch.ones(
            (1, sequence_length),
            dtype=torch.bool
        )

        x = x.to(DEVICE)

        mask = mask.to(DEVICE)

        logits, attention_weights = model(
            x,
            mask
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predicted_index = int(
            torch.argmax(
                probabilities,
                dim=1
            ).item()
        )

        probability_pleural = float(
            probabilities[
                0,
                1
            ].item()
        )

        probability_normal = float(
            probabilities[
                0,
                0
            ].item()
        )

        true_index = (
            1
            if label == "Pleural_abnormality"
            else 0
        )

        predicted_label = (
            "Pleural_abnormality"
            if predicted_index == 1
            else "Normal"
        )

        true_label = (
            "Pleural_abnormality"
            if true_index == 1
            else "Normal"
        )

        attention_values = (
            attention_weights[
                0
            ]
            .cpu()
            .numpy()
        )

        max_attention_index = int(
            np.argmax(
                attention_values
            )
        )

        max_attention_start = float(
            rows.iloc[
                max_attention_index
            ]["start_sec"]
        )

        max_attention_end = float(
            rows.iloc[
                max_attention_index
            ]["end_sec"]
        )

        all_true.append(
            true_index
        )

        all_pred.append(
            predicted_index
        )

        all_prob.append(
            probability_pleural
        )

        recording_results.append({

            "recording_id":
                recording_id,

            "true_label":
                true_label,

            "predicted_label":
                predicted_label,

            "true_index":
                true_index,

            "predicted_index":
                predicted_index,

            "prob_normal":
                probability_normal,

            "prob_pleural_abnormality":
                probability_pleural,

            "num_lungbeats":
                sequence_length,

            "max_attention_lungbeat_index":
                max_attention_index,

            "max_attention_start_sec":
                max_attention_start,

            "max_attention_end_sec":
                max_attention_end,
        })

        print(
            f"[{index + 1:02d}/"
            f"{len(test_dataset):02d}] "
            f"{recording_id} | "
            f"True: {true_label} | "
            f"Pred: {predicted_label} | "
            f"P(Pleural): "
            f"{probability_pleural:.4f}"
        )


elapsed = time.time() - start_time

print()
print(
    "Inference completed in:",
    f"{elapsed:.2f} seconds"
)

print()


# ================================================================
# METRICS
# ================================================================

y_true = np.asarray(
    all_true,
    dtype=int
)

y_pred = np.asarray(
    all_pred,
    dtype=int
)

y_prob = np.asarray(
    all_prob,
    dtype=float
)


accuracy = accuracy_score(
    y_true,
    y_pred
)

balanced_accuracy = (
    balanced_accuracy_score(
        y_true,
        y_pred
    )
)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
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

except ValueError:

    roc_auc = np.nan


cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)


# ================================================================
# CLASS-WISE METRICS
# ================================================================

tn, fp, fn, tp = cm.ravel()

normal_sensitivity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0
)

normal_specificity = (
    tp / (tp + fn)
    if (tp + fn) > 0
    else 0
)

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


# ================================================================
# PRINT RESULTS
# ================================================================

print("=" * 70)
print("FINAL RECORDING-LEVEL TEST RESULTS")
print("=" * 70)
print()

print(
    f"Testing Recordings : {len(y_true)}"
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
    f"F1                      : {f1:.4f}"
)

print(
    f"Balanced Accuracy        : "
    f"{balanced_accuracy:.4f}"
)

print(
    f"MCC                      : {mcc:.4f}"
)

print(
    f"Cohen Kappa              : {kappa:.4f}"
)

print(
    f"ROC-AUC                  : {roc_auc:.4f}"
)

print()

print("Confusion Matrix:")
print()

print(
    "                         "
    "Normal  Pleural_abnormality"
)

print(
    f"Normal                  "
    f"{tn:6d} "
    f"{fp:20d}"
)

print(
    f"Pleural_abnormality     "
    f"{fn:6d} "
    f"{tp:20d}"
)

print()

print("Class-wise Results:")
print()

print("Normal")

print(
    f"Sensitivity = "
    f"{normal_sensitivity:.4f}"
)

print(
    f"Specificity = "
    f"{normal_specificity:.4f}"
)

print()

print("Pleural_abnormality")

print(
    f"Sensitivity = "
    f"{pleural_sensitivity:.4f}"
)

print(
    f"Specificity = "
    f"{pleural_specificity:.4f}"
)

print()

print("Classification Report:")
print()

print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "Normal",
            "Pleural_abnormality"
        ],
        digits=4,
        zero_division=0
    )
)


# ================================================================
# SAVE RECORDING PREDICTIONS
# ================================================================

recording_predictions_path = os.path.join(
    RESULT_ROOT,
    "recording_temporal_cnn_bilstm_test_predictions.csv"
)

recording_predictions_df = pd.DataFrame(
    recording_results
)

recording_predictions_df.to_csv(
    recording_predictions_path,
    index=False
)


# ================================================================
# SAVE METRICS
# ================================================================

metrics_path = os.path.join(
    RESULT_ROOT,
    "recording_temporal_cnn_bilstm_test_metrics.csv"
)

metrics_df = pd.DataFrame([{

    "model":
        "Recording_Temporal_CNN_BiLSTM",

    "test_recordings":
        len(y_true),

    "accuracy":
        accuracy,

    "precision":
        precision,

    "recall":
        recall,

    "f1":
        f1,

    "balanced_accuracy":
        balanced_accuracy,

    "mcc":
        mcc,

    "cohen_kappa":
        kappa,

    "roc_auc":
        roc_auc,

    "normal_sensitivity":
        normal_sensitivity,

    "normal_specificity":
        normal_specificity,

    "pleural_sensitivity":
        pleural_sensitivity,

    "pleural_specificity":
        pleural_specificity,

    "true_negative":
        tn,

    "false_positive":
        fp,

    "false_negative":
        fn,

    "true_positive":
        tp,

}])

metrics_df.to_csv(
    metrics_path,
    index=False
)


# ================================================================
# SAVE CONFUSION MATRIX
# ================================================================

cm_path = os.path.join(
    RESULT_ROOT,
    "recording_temporal_cnn_bilstm_test_confusion_matrix.csv"
)

cm_df = pd.DataFrame(
    cm,
    index=[
        "Normal",
        "Pleural_abnormality"
    ],
    columns=[
        "Normal",
        "Pleural_abnormality"
    ]
)

cm_df.to_csv(
    cm_path
)


# ================================================================
# SAVE CLASSIFICATION REPORT
# ================================================================

report_path = os.path.join(
    RESULT_ROOT,
    "recording_temporal_cnn_bilstm_test_classification_report.txt"
)

report = classification_report(
    y_true,
    y_pred,
    target_names=[
        "Normal",
        "Pleural_abnormality"
    ],
    digits=4,
    zero_division=0
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "PLEURAL RECORDING-LEVEL "
        "TEMPORAL CNN-BiLSTM\n"
    )

    f.write(
        "FINAL UNTOUCHED TEST "
        "EVALUATION\n\n"
    )

    f.write(
        f"Test Recordings: "
        f"{len(y_true)}\n\n"
    )

    f.write(
        f"Accuracy: {accuracy:.4f}\n"
    )

    f.write(
        f"Precision: {precision:.4f}\n"
    )

    f.write(
        f"Recall: {recall:.4f}\n"
    )

    f.write(
        f"F1: {f1:.4f}\n"
    )

    f.write(
        f"Balanced Accuracy: "
        f"{balanced_accuracy:.4f}\n"
    )

    f.write(
        f"MCC: {mcc:.4f}\n"
    )

    f.write(
        f"Cohen Kappa: {kappa:.4f}\n"
    )

    f.write(
        f"ROC-AUC: {roc_auc:.4f}\n\n"
    )

    f.write(
        "Confusion Matrix:\n"
    )

    f.write(
        str(cm_df)
    )

    f.write(
        "\n\nClassification Report:\n"
    )

    f.write(report)


# ================================================================
# FINAL OUTPUT
# ================================================================

print("=" * 70)
print("RECORDING-LEVEL TEST EVALUATION COMPLETED")
print("=" * 70)
print()

print("Recording Predictions:")
print(recording_predictions_path)
print()

print("Metrics:")
print(metrics_path)
print()

print("Confusion Matrix:")
print(cm_path)
print()

print("Classification Report:")
print(report_path)
print()

print("IMPORTANT:")
print(
    "This is the FINAL untouched test-set "
    "recording-level evaluation."
)
print(
    "Do not use test performance for model "
    "selection or further tuning."
)