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
    confusion_matrix
)

# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"

DATASET_ROOT = os.path.join(
    BASE_DIR,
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
    BASE_DIR,
    "models",
    "restrictive",
    "BRACETS_ILD",
    "ResNet18"
)

RESULT_ROOT = os.path.join(
    BASE_DIR,
    "results",
    "Restrictive",
    "BRACETS_ILD",
    "ResNet18"
)

os.makedirs(RESULT_ROOT, exist_ok=True)

# ============================================================
# SETTINGS
# ============================================================

BATCH_SIZE = 64
NUM_CLASSES = 2

LABEL_MAP = {
    "Healthy": 0,
    "ILD": 1
}

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print()
print("=" * 80)
print("BRACETS ILD — RESNET18 SUBJECT-LEVEL EVALUATION")
print("=" * 80)
print()
print("Device:", device)
print("Dataset Root:", DATASET_ROOT)
print("Model Root:", MODEL_ROOT)

# ============================================================
# DATASET
# ============================================================

class BRACETSLogMelDataset(Dataset):

    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        feature_path = row["feature_path"]

        feature = np.load(feature_path).astype(np.float32)

        # Expected shape: [64, 126]
        if feature.ndim == 2:
            feature = np.expand_dims(feature, axis=0)

        feature = torch.tensor(
            feature,
            dtype=torch.float32
        )

        label = LABEL_MAP[row["diagnosis"]]

        return (
            feature,
            torch.tensor(label, dtype=torch.long)
        )

# ============================================================
# RESNET BASIC BLOCK
# ============================================================

class BasicBlock(nn.Module):

    expansion = 1

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1
    ):

        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(
            out_channels
        )

        self.relu = nn.ReLU(
            inplace=True
        )

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(
            out_channels
        )

        self.shortcut = nn.Sequential()

        if (
            stride != 1
            or in_channels != out_channels
        ):

            self.shortcut = nn.Sequential(

                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),

                nn.BatchNorm2d(
                    out_channels
                )
            )

    def forward(self, x):

        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + self.shortcut(identity)

        out = self.relu(out)

        return out


# ============================================================
# RESNET18
# ============================================================

class ResNet18(nn.Module):

    def __init__(
        self,
        num_classes=2
    ):

        super().__init__()

        self.in_channels = 64

        self.conv1 = nn.Conv2d(
            1,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(64)

        self.relu = nn.ReLU(
            inplace=True
        )

        self.maxpool = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1
        )

        self.layer1 = self._make_layer(
            64,
            2,
            stride=1
        )

        self.layer2 = self._make_layer(
            128,
            2,
            stride=2
        )

        self.layer3 = self._make_layer(
            256,
            2,
            stride=2
        )

        self.layer4 = self._make_layer(
            512,
            2,
            stride=2
        )

        self.avgpool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        self.fc = nn.Linear(
            512,
            num_classes
        )

        self._initialize_weights()

    def _make_layer(
        self,
        out_channels,
        blocks,
        stride
    ):

        layers = []

        layers.append(
            BasicBlock(
                self.in_channels,
                out_channels,
                stride
            )
        )

        self.in_channels = out_channels

        for _ in range(
            1,
            blocks
        ):

            layers.append(
                BasicBlock(
                    self.in_channels,
                    out_channels
                )
            )

        return nn.Sequential(
            *layers
        )

    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(
                module,
                nn.Conv2d
            ):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

            elif isinstance(
                module,
                nn.BatchNorm2d
            ):

                nn.init.constant_(
                    module.weight,
                    1
                )

                nn.init.constant_(
                    module.bias,
                    0
                )

            elif isinstance(
                module,
                nn.Linear
            ):

                nn.init.normal_(
                    module.weight,
                    0,
                    0.01
                )

                nn.init.constant_(
                    module.bias,
                    0
                )

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)

        x = torch.flatten(
            x,
            1
        )

        x = self.fc(x)

        return x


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

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    sensitivity = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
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

        auc = roc_auc_score(
            y_true,
            y_prob
        )

    except:

        auc = np.nan

    return {

        "accuracy": accuracy,

        "balanced_accuracy":
            balanced_accuracy,

        "precision":
            precision,

        "sensitivity_recall":
            sensitivity,

        "specificity":
            specificity,

        "f1":
            f1,

        "mcc":
            mcc,

        "kappa":
            kappa,

        "roc_auc":
            auc,

        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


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
# FIVE-FOLD OOF EVALUATION
# ============================================================

all_subject_predictions = []
all_fold_metrics = []

for fold in range(1, 6):

    print()
    print("=" * 80)
    print(
        f"BRACETS RESNET18 — TEST FOLD {fold}"
    )
    print("=" * 80)

    fold_column = f"Fold{fold}"

    test_subjects = (
        folds[
            folds[fold_column] == "Test"
        ]["SubjectID"]
        .tolist()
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
    # DATASET
    # --------------------------------------------------------

    test_dataset = BRACETSLogMelDataset(
        test_df
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = ResNet18(
        num_classes=NUM_CLASSES
    ).to(device)

    model_path = os.path.join(
        MODEL_ROOT,
        f"fold_{fold}_best.pth"
    )

    if not os.path.exists(model_path):

        raise FileNotFoundError(
            f"Checkpoint not found:\n{model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        "Checkpoint:",
        model_path
    )

    # --------------------------------------------------------
    # LUNGBEAT PREDICTIONS
    # --------------------------------------------------------

    lungbeat_probabilities = []
    lungbeat_true = []

    with torch.no_grad():

        for features, labels in test_loader:

            features = features.to(
                device
            )

            outputs = model(
                features
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[:, 1]

            lungbeat_probabilities.extend(
                probabilities.cpu().numpy()
            )

            lungbeat_true.extend(
                labels.numpy()
            )

    lungbeat_probabilities = np.array(
        lungbeat_probabilities
    )

    lungbeat_true = np.array(
        lungbeat_true
    )

    test_df = test_df.reset_index(
        drop=True
    )

    test_df[
        "lungbeat_probability_ILD"
    ] = lungbeat_probabilities

    # ========================================================
    # RECORDING LEVEL
    # ========================================================

    recording_predictions = []

    for (
        subject_id,
        recording_id
    ), group in test_df.groupby(
        [
            "subject_id",
            "recording_id"
        ]
    ):

        probability = group[
            "lungbeat_probability_ILD"
        ].mean()

        true_label = int(
            group["label"].iloc[0]
        )

        recording_predictions.append({

            "subject_id":
                subject_id,

            "recording_id":
                recording_id,

            "true_label":
                true_label,

            "predicted_probability_ILD":
                probability
        })

    recording_df = pd.DataFrame(
        recording_predictions
    )

    # ========================================================
    # SUBJECT LEVEL
    # ========================================================

    subject_predictions = []

    for (
        subject_id,
        group
    ) in recording_df.groupby(
        "subject_id"
    ):

        probability = group[
            "predicted_probability_ILD"
        ].mean()

        true_label = int(
            group["true_label"].iloc[0]
        )

        diagnosis = (
            "ILD"
            if true_label == 1
            else "Healthy"
        )

        subject_predictions.append({

            "fold":
                fold,

            "subject_id":
                subject_id,

            "diagnosis":
                diagnosis,

            "true_label":
                true_label,

            "predicted_probability_ILD":
                probability,

            "predicted_label":
                int(probability >= 0.50),

            "lungbeat_count":
                len(
                    test_df[
                        test_df[
                            "subject_id"
                        ] == subject_id
                    ]
                ),

            "recording_count":
                len(group)
        })

    subject_df = pd.DataFrame(
        subject_predictions
    )

    all_subject_predictions.append(
        subject_df
    )

    # --------------------------------------------------------
    # FOLD METRICS
    # --------------------------------------------------------

    y_true = subject_df[
        "true_label"
    ].values

    y_pred = subject_df[
        "predicted_label"
    ].values

    y_prob = subject_df[
        "predicted_probability_ILD"
    ].values

    metrics = calculate_metrics(
        y_true,
        y_pred,
        y_prob
    )

    metrics["fold"] = fold

    metrics["subjects"] = len(
        subject_df
    )

    all_fold_metrics.append(
        metrics
    )

    print()
    print("SUBJECT-LEVEL RESULTS")

    for key, value in metrics.items():

        if key not in [
            "fold",
            "subjects",
            "tn",
            "fp",
            "fn",
            "tp"
        ]:

            print(
                f"{key:25s}: "
                f"{value:.4f}"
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


# ============================================================
# FINAL POOLED OOF RESULTS
# ============================================================

all_subject_df = pd.concat(
    all_subject_predictions,
    ignore_index=True
)

all_subject_df = all_subject_df.sort_values(
    "subject_id"
)

y_true = all_subject_df[
    "true_label"
].values

y_pred = all_subject_df[
    "predicted_label"
].values

y_prob = all_subject_df[
    "predicted_probability_ILD"
].values

final_metrics = calculate_metrics(
    y_true,
    y_pred,
    y_prob
)

print()
print("=" * 80)
print("FINAL RESNET18 — POOLED SUBJECT-LEVEL OOF RESULTS")
print("=" * 80)

print()

print(
    "Subjects:",
    len(all_subject_df)
)

for key, value in final_metrics.items():

    if key not in [
        "tn",
        "fp",
        "fn",
        "tp"
    ]:

        print(
            f"{key:25s}: {value:.4f}"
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

# ============================================================
# SAVE RESULTS
# ============================================================

subject_prediction_path = os.path.join(
    RESULT_ROOT,
    "resnet18_all_subjects_out_of_fold_predictions.csv"
)

fold_metrics_path = os.path.join(
    RESULT_ROOT,
    "resnet18_fold_subject_metrics.csv"
)

final_metrics_path = os.path.join(
    RESULT_ROOT,
    "resnet18_final_pooled_subject_metrics.csv"
)

all_subject_df.to_csv(
    subject_prediction_path,
    index=False
)

pd.DataFrame(
    all_fold_metrics
).sort_values(
    "fold"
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
print(subject_prediction_path)
print(fold_metrics_path)
print(final_metrics_path)

print()
print("=" * 80)
print("RESNET18 EVALUATION COMPLETED")
print("=" * 80)