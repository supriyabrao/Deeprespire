import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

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
)

# ============================================================
# CONFIG
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PROJECT_ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"

DATASET_ROOT = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "restrictive",
    "bracets_ild_v2"
)

MANIFEST_PATH = os.path.join(
    DATASET_ROOT,
    "bracets_ild_v2_logmel_manifest.csv"
)

FOLDS_PATH = os.path.join(
    DATASET_ROOT,
    "bracets_ild_v2_subject_folds.csv"
)

MODEL_ROOT = os.path.join(
    PROJECT_ROOT,
    "models",
    "restrictive",
    "BRACETS_ILD",
    "CNN_Attention"
)

RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "results",
    "Restrictive",
    "BRACETS_ILD",
    "CNN_Attention"
)

os.makedirs(RESULT_ROOT, exist_ok=True)

BATCH_SIZE = 64
N_MELS = 64
EXPECTED_TIME = 126


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 80)
print("BRACETS ILD — CNN-ATTENTION SUBJECT-LEVEL EVALUATION")
print("=" * 80)

print()
print("Device       :", DEVICE)
print("Dataset Root :", DATASET_ROOT)
print("Model Root   :", MODEL_ROOT)


# ============================================================
# DATASET
# ============================================================

class BRACETSLogMelDataset(Dataset):

    def __init__(self, dataframe):

        self.df = dataframe.reset_index(drop=True)

        self.labels = []

        for diagnosis in self.df["diagnosis"]:

            if diagnosis == "Healthy":
                self.labels.append(0)

            elif diagnosis == "ILD":
                self.labels.append(1)

            else:
                raise ValueError(
                    f"Unknown diagnosis: {diagnosis}"
                )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        feature_path = row["feature_path"]

        if not os.path.exists(feature_path):

            raise FileNotFoundError(
                f"Feature not found:\n{feature_path}"
            )

        feature = np.load(feature_path)

        feature = feature.astype(
            np.float32
        )

        if feature.shape != (
            N_MELS,
            EXPECTED_TIME
        ):

            raise ValueError(
                f"Unexpected feature shape "
                f"{feature.shape}; expected "
                f"{(N_MELS, EXPECTED_TIME)}"
            )

        # [64,126] -> [1,64,126]

        feature = np.expand_dims(
            feature,
            axis=0
        )

        feature = torch.tensor(
            feature,
            dtype=torch.float32
        )

        label = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return feature, label


# ============================================================
# CNN + TEMPORAL ATTENTION MODEL
# ============================================================

class CNNAttention(nn.Module):

    def __init__(self):

        super().__init__()

        # ----------------------------------------------------
        # CNN
        # ----------------------------------------------------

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

        # Input: 64 x 126
        #
        # After 3 MaxPool2d(2):
        #
        # 64 -> 32 -> 16 -> 8
        # 126 -> 63 -> 31 -> 15
        #
        # Therefore:
        #
        # CNN feature dimension = 128 * 8

        self.feature_dimension = 128 * 8

        # ----------------------------------------------------
        # TEMPORAL ATTENTION
        # ----------------------------------------------------

        self.attention = nn.Sequential(

            nn.Linear(
                self.feature_dimension,
                256
            ),

            nn.Tanh(),

            nn.Linear(
                256,
                1
            )
        )

        # ----------------------------------------------------
        # CLASSIFIER
        # ----------------------------------------------------

        self.dropout = nn.Dropout(0.4)

        self.classifier = nn.Linear(
            self.feature_dimension,
            2
        )

    def forward(self, x):

        # [B,1,64,126]

        x = self.cnn(x)

        # [B,128,8,15]

        batch_size = x.size(0)

        channels = x.size(1)

        mel_bins = x.size(2)

        time_steps = x.size(3)

        # Move time dimension

        x = x.permute(
            0,
            3,
            1,
            2
        )

        # [B,time,128,8]

        x = x.contiguous().view(
            batch_size,
            time_steps,
            channels * mel_bins
        )

        # [B,time,1024]

        attention_scores = self.attention(x)

        # [B,time,1]

        attention_weights = torch.softmax(
            attention_scores,
            dim=1
        )

        weighted_features = (
            x * attention_weights
        )

        representation = torch.sum(
            weighted_features,
            dim=1
        )

        # [B,1024]

        representation = self.dropout(
            representation
        )

        output = self.classifier(
            representation
        )

        return output


# ============================================================
# METRICS
# ============================================================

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
        else 0.0
    )

    if len(np.unique(y_true)) == 2:

        roc_auc = roc_auc_score(
            y_true,
            y_prob
        )

    else:

        roc_auc = np.nan

    metrics = {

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

        "tn":
            int(tn),

        "fp":
            int(fp),

        "fn":
            int(fn),

        "tp":
            int(tp),
    }

    return metrics, cm


# ============================================================
# LOAD DATA
# ============================================================

manifest = pd.read_csv(
    MANIFEST_PATH
)

folds = pd.read_csv(
    FOLDS_PATH
)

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
print(
    "Total LungBeats:",
    len(manifest)
)

print(
    "Subjects:",
    manifest["subject_id"].nunique()
)

print()
print(
    manifest["diagnosis"].value_counts()
)


# ============================================================
# STORAGE
# ============================================================

all_subject_predictions = []

fold_metrics = []


# ============================================================
# FIVE FOLD EVALUATION
# ============================================================

for fold in range(1, 6):

    print()
    print("=" * 80)

    print(
        f"BRACETS CNN-ATTENTION — TEST FOLD {fold}"
    )

    print("=" * 80)

    fold_column = f"Fold{fold}"

    test_subjects = (
        folds[
            folds[fold_column] == "Test"
        ]["SubjectID"]
        .tolist()
    )

    test_subjects = sorted(
        test_subjects
    )

    test_df = manifest[
        manifest["subject_id"].isin(
            test_subjects
        )
    ].copy()

    print()
    print(
        "Test subjects:",
        len(test_subjects)
    )

    print(
        "Test LungBeats:",
        len(test_df)
    )

    # --------------------------------------------------------
    # CHECKPOINT
    # --------------------------------------------------------

    checkpoint_path = os.path.join(
        MODEL_ROOT,
        f"fold_{fold}_best.pth"
    )

    print()
    print(
        "Checkpoint:",
        checkpoint_path
    )

    if not os.path.exists(
        checkpoint_path
    ):

        raise FileNotFoundError(
            f"\nCheckpoint not found:\n"
            f"{checkpoint_path}\n\n"
            f"Check the CNN-Attention model directory."
        )

    # --------------------------------------------------------
    # DATA LOADER
    # --------------------------------------------------------

    dataset = BRACETSLogMelDataset(
        test_df
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = CNNAttention().to(
        DEVICE
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    if isinstance(
        checkpoint,
        dict
    ) and "model_state_dict" in checkpoint:

        state_dict = checkpoint[
            "model_state_dict"
        ]

    else:

        state_dict = checkpoint

    model.load_state_dict(
        state_dict
    )

    model.eval()

    # --------------------------------------------------------
    # LUNGBEAT PREDICTIONS
    # --------------------------------------------------------

    probabilities = []

    targets = []

    with torch.no_grad():

        for inputs, labels in loader:

            inputs = inputs.to(
                DEVICE,
                non_blocking=True
            )

            outputs = model(
                inputs
            )

            probs = torch.softmax(
                outputs,
                dim=1
            )[:, 1]

            probabilities.extend(
                probs.cpu().numpy()
            )

            targets.extend(
                labels.cpu().numpy()
            )

    test_df = test_df.reset_index(
        drop=True
    )

    test_df[
        "lungbeat_probability_ILD"
    ] = probabilities

    test_df[
        "lungbeat_true_label"
    ] = targets

    # --------------------------------------------------------
    # SUBJECT-LEVEL AGGREGATION
    #
    # Mean probability across all LungBeats
    # belonging to each subject.
    # --------------------------------------------------------

    subject_rows = []

    for subject_id, group in test_df.groupby(
        "subject_id",
        sort=True
    ):

        true_label = int(
            group[
                "lungbeat_true_label"
            ].iloc[0]
        )

        subject_probability = float(
            group[
                "lungbeat_probability_ILD"
            ].mean()
        )

        predicted_label = int(
            subject_probability >= 0.5
        )

        diagnosis = (
            "ILD"
            if true_label == 1
            else "Healthy"
        )

        if "recording_id" in group.columns:

            recording_count = (
                group[
                    "recording_id"
                ].nunique()
            )

        else:

            recording_count = np.nan

        subject_rows.append({

            "fold":
                fold,

            "subject_id":
                subject_id,

            "diagnosis":
                diagnosis,

            "true_label":
                true_label,

            "predicted_probability_ILD":
                subject_probability,

            "predicted_label":
                predicted_label,

            "lungbeat_count":
                len(group),

            "recording_count":
                recording_count,
        })

    subject_df = pd.DataFrame(
        subject_rows
    )

    # --------------------------------------------------------
    # FOLD METRICS
    # --------------------------------------------------------

    y_true = subject_df[
        "true_label"
    ].to_numpy()

    y_pred = subject_df[
        "predicted_label"
    ].to_numpy()

    y_prob = subject_df[
        "predicted_probability_ILD"
    ].to_numpy()

    metrics, cm = calculate_metrics(
        y_true,
        y_pred,
        y_prob
    )

    fold_metrics.append({

        **metrics,

        "fold":
            fold,

        "subjects":
            len(subject_df),
    })

    all_subject_predictions.append(
        subject_df
    )

    print()
    print(
        "SUBJECT-LEVEL RESULTS"
    )

    print()

    for key in [

        "accuracy",
        "balanced_accuracy",
        "precision",
        "sensitivity_recall",
        "specificity",
        "f1",
        "mcc",
        "kappa",
        "roc_auc",

    ]:

        print(
            f"{key:24s}: "
            f"{metrics[key]:.4f}"
        )

    print()
    print(
        "Confusion Matrix:"
    )

    print(cm)


# ============================================================
# POOLED OOF SUBJECT RESULTS
# ============================================================

all_subjects_df = pd.concat(
    all_subject_predictions,
    ignore_index=True
)

# ------------------------------------------------------------
# VERIFY ONE PREDICTION PER SUBJECT
# ------------------------------------------------------------

subject_counts = (
    all_subjects_df
    .groupby("subject_id")
    .size()
)

if not (
    subject_counts == 1
).all():

    duplicate_subjects = (
        subject_counts[
            subject_counts > 1
        ]
    )

    raise RuntimeError(
        "Some subjects appear more than once "
        "in the pooled OOF predictions:\n"
        f"{duplicate_subjects}"
    )

# ------------------------------------------------------------
# FINAL METRICS
# ------------------------------------------------------------

y_true = all_subjects_df[
    "true_label"
].to_numpy()

y_pred = all_subjects_df[
    "predicted_label"
].to_numpy()

y_prob = all_subjects_df[
    "predicted_probability_ILD"
].to_numpy()

final_metrics, final_cm = calculate_metrics(
    y_true,
    y_pred,
    y_prob
)

print()
print("=" * 80)
print(
    "FINAL CNN-ATTENTION — "
    "POOLED SUBJECT-LEVEL OOF RESULTS"
)
print("=" * 80)

print()

print(
    "Subjects:",
    len(all_subjects_df)
)

print()

for key in [

    "accuracy",
    "balanced_accuracy",
    "precision",
    "sensitivity_recall",
    "specificity",
    "f1",
    "mcc",
    "kappa",
    "roc_auc",

]:

    print(
        f"{key:24s}: "
        f"{final_metrics[key]:.4f}"
    )

print()
print(
    "Confusion Matrix:"
)

print(final_cm)


# ============================================================
# SAVE RESULTS
# ============================================================

all_subjects_path = os.path.join(
    RESULT_ROOT,
    "cnn_attention_all_subjects_out_of_fold_predictions.csv"
)

fold_metrics_path = os.path.join(
    RESULT_ROOT,
    "cnn_attention_fold_subject_metrics.csv"
)

final_metrics_path = os.path.join(
    RESULT_ROOT,
    "cnn_attention_final_pooled_subject_metrics.csv"
)

all_subjects_df.to_csv(
    all_subjects_path,
    index=False
)

pd.DataFrame(
    fold_metrics
).to_csv(
    fold_metrics_path,
    index=False
)

pd.DataFrame(
    [final_metrics]
).to_csv(
    final_metrics_path,
    index=False
)

print()
print("=" * 80)
print("RESULTS SAVED")
print("=" * 80)

print()
print(
    all_subjects_path
)

print(
    fold_metrics_path
)

print(
    final_metrics_path
)

print()
print("=" * 80)
print("CNN-ATTENTION EVALUATION COMPLETED")
print("=" * 80)