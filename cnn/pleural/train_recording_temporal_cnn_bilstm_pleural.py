import os
import time
import copy
import random
import warnings

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    cohen_kappa_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# PROJECT PATHS
# ============================================================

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

TRAIN_CSV = os.path.join(
    DATASET_ROOT,
    "train_logmel_manifest.csv"
)

VAL_CSV = os.path.join(
    DATASET_ROOT,
    "validation_logmel_manifest.csv"
)

MODEL_ROOT = os.path.join(
    PROJECT_ROOT,
    "models",
    "pleural",
    "recording_temporal_cnn_bilstm"
)

RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "results",
    "Pleural",
    "Recording_Temporal_CNN_BiLSTM"
)

os.makedirs(
    MODEL_ROOT,
    exist_ok=True
)

os.makedirs(
    RESULT_ROOT,
    exist_ok=True
)


BEST_MODEL_PATH = os.path.join(
    MODEL_ROOT,
    "best_recording_temporal_cnn_bilstm_pleural.pth"
)

HISTORY_PATH = os.path.join(
    RESULT_ROOT,
    "recording_temporal_cnn_bilstm_training_history.csv"
)

VALIDATION_RESULTS_PATH = os.path.join(
    RESULT_ROOT,
    "recording_temporal_cnn_bilstm_validation_results.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

N_MELS = 128
TIME_BINS = 63

BATCH_SIZE = 4

NUM_EPOCHS = 100

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

PATIENCE = 12

NUM_WORKERS = 0

HIDDEN_SIZE = 128

NUM_LSTM_LAYERS = 2

DROPOUT = 0.4


CLASS_NAMES = [
    "Normal",
    "Pleural_abnormality"
]


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 75)
print("PLEURAL RECORDING-LEVEL TEMPORAL CNN-BiLSTM")
print("=" * 75)

print()
print("Device :", DEVICE)

print()
print("Project Root :")
print(PROJECT_ROOT)

print()
print("Dataset Root :")
print(DATASET_ROOT)

print()
print("Feature Root :")
print(FEATURE_ROOT)


# ============================================================
# FILE CHECK
# ============================================================

if not os.path.exists(TRAIN_CSV):

    raise FileNotFoundError(
        f"Training manifest not found:\n{TRAIN_CSV}"
    )

if not os.path.exists(VAL_CSV):

    raise FileNotFoundError(
        f"Validation manifest not found:\n{VAL_CSV}"
    )


# ============================================================
# LOAD MANIFESTS
# ============================================================

train_df = pd.read_csv(
    TRAIN_CSV
)

val_df = pd.read_csv(
    VAL_CSV
)


print()
print("Training LungBeats   :", len(train_df))
print("Validation LungBeats :", len(val_df))


# ============================================================
# REQUIRED COLUMNS
# ============================================================

required_columns = [
    "recording_id",
    "target",
    "feature_path",
    "segment_index"
]

for column in required_columns:

    if column not in train_df.columns:

        raise ValueError(
            f"Missing column in training manifest: {column}"
        )

    if column not in val_df.columns:

        raise ValueError(
            f"Missing column in validation manifest: {column}"
        )


# ============================================================
# LABEL CONVERSION
# ============================================================

def convert_label(value):

    if isinstance(value, str):

        value = value.strip()

        if value.lower() == "normal":
            return 0

        if value.lower() in [
            "pleural_abnormality",
            "pleural abnormality"
        ]:
            return 1

    if value in [0, 1]:
        return int(value)

    raise ValueError(
        f"Unknown label: {value}"
    )


train_df["_label"] = train_df[
    "target"
].apply(convert_label)

val_df["_label"] = val_df[
    "target"
].apply(convert_label)


# ============================================================
# RECORDING LABEL CONSISTENCY
# ============================================================

def check_recording_labels(
    df,
    split_name
):

    counts = (
        df.groupby(
            "recording_id"
        )["_label"]
        .nunique()
    )

    inconsistent = counts[
        counts > 1
    ]

    if len(inconsistent) > 0:

        raise ValueError(
            f"{split_name} contains recordings "
            f"with multiple labels:\n"
            f"{inconsistent}"
        )


check_recording_labels(
    train_df,
    "Training"
)

check_recording_labels(
    val_df,
    "Validation"
)
# ============================================================
# VERIFY FEATURE PATHS BEFORE TRAINING
# ============================================================

print()
print("=" * 75)
print("VERIFYING RECORDING-LEVEL FEATURE PATHS")
print("=" * 75)


def verify_groups(
    groups,
    split_name
):

    total = 0
    failed = []

    for group in groups:

        for path in group[
            "feature_paths"
        ]:

            total += 1

            try:

                resolved = resolve_feature_path(
                    path
                )

            except FileNotFoundError:

                failed.append(
                    path
                )

    print()
    print(
        f"{split_name} feature paths checked :",
        total
    )

    print(
        f"{split_name} failed paths         :",
        len(failed)
    )

    if failed:

        print()
        print(
            "First missing paths:"
        )

        for path in failed[:20]:

            print(
                path
            )

        raise FileNotFoundError(
            f"\n{split_name} contains "
            f"{len(failed)} unresolved feature paths."
        )


    verify_groups(
        train_groups,
        "Training"
    )

    verify_groups(
        val_groups,
        "Validation"
    )

    print()
    print(
        "ALL RECORDING-LEVEL FEATURE PATHS VERIFIED."
    )

# ============================================================
# SORT TEMPORALLY
# ============================================================

train_df = train_df.sort_values(
    [
        "recording_id",
        "segment_index"
    ]
).reset_index(
    drop=True
)

val_df = val_df.sort_values(
    [
        "recording_id",
        "segment_index"
    ]
).reset_index(
    drop=True
)


# ============================================================
# BUILD RECORDING GROUPS
# ============================================================

def build_recording_groups(
    df
):

    groups = []

    for recording_id, group in df.groupby(
        "recording_id",
        sort=False
    ):

        group = group.sort_values(
            "segment_index"
        )

        feature_paths = (
            group[
                "feature_path"
            ]
            .astype(str)
            .tolist()
        )

        label = int(
            group[
                "_label"
            ].iloc[0]
        )

        groups.append(
            {
                "recording_id":
                    recording_id,

                "feature_paths":
                    feature_paths,

                "label":
                    label
            }
        )

    return groups


train_groups = build_recording_groups(
    train_df
)

val_groups = build_recording_groups(
    val_df
)


print()
print("=" * 75)
print("RECORDING-LEVEL DATASET")
print("=" * 75)

print()
print(
    "Training Recordings   :",
    len(train_groups)
)

print(
    "Validation Recordings :",
    len(val_groups)
)


# ============================================================
# RECORDING DISTRIBUTION
# ============================================================

def print_distribution(
    groups,
    name
):

    labels = [
        item["label"]
        for item in groups
    ]

    counts = pd.Series(
        labels
    ).value_counts().sort_index()

    print()
    print(
        f"{name} Recording Distribution:"
    )

    for index, count in counts.items():

        print(
            f"{CLASS_NAMES[index]:22s}: {count}"
        )


print_distribution(
    train_groups,
    "Training"
)

print_distribution(
    val_groups,
    "Validation"
)


# ============================================================
# SEQUENCE LENGTH STATISTICS
# ============================================================

def print_sequence_statistics(
    groups,
    name
):

    lengths = np.array(
        [
            len(item["feature_paths"])
            for item in groups
        ]
    )

    print()
    print(
        f"{name} LungBeat Sequence Statistics:"
    )

    print(
        "Minimum :",
        lengths.min()
    )

    print(
        "Maximum :",
        lengths.max()
    )

    print(
        "Mean    :",
        f"{lengths.mean():.2f}"
    )

    print(
        "Median  :",
        f"{np.median(lengths):.2f}"
    )


print_sequence_statistics(
    train_groups,
    "Training"
)

print_sequence_statistics(
    val_groups,
    "Validation"
)


# ============================================================
# FEATURE PATH RESOLUTION
# ============================================================

def resolve_feature_path(path):

    path = str(path).strip()

    # --------------------------------------------------------
    # 1. Absolute path
    # --------------------------------------------------------
    if os.path.isabs(path) and os.path.exists(path):
        return path

    # --------------------------------------------------------
    # Normalize Windows separators
    # --------------------------------------------------------
    normalized = path.replace("/", os.sep)

    # --------------------------------------------------------
    # 2. Path already relative to Feature Root
    #
    # Example:
    # train\DP99_seg_0000.npy
    #
    # becomes:
    # datasets\pleural\logmel_features\train\DP99_seg_0000.npy
    # --------------------------------------------------------
    candidate = os.path.join(
        FEATURE_ROOT,
        normalized
    )

    if os.path.exists(candidate):
        return candidate

    # --------------------------------------------------------
    # 3. Path relative to Dataset Root
    # --------------------------------------------------------
    candidate = os.path.join(
        DATASET_ROOT,
        normalized
    )

    if os.path.exists(candidate):
        return candidate

    # --------------------------------------------------------
    # 4. Path relative to Project Root
    # --------------------------------------------------------
    candidate = os.path.join(
        PROJECT_ROOT,
        normalized
    )

    if os.path.exists(candidate):
        return candidate

    # --------------------------------------------------------
    # 5. Search recursively inside Feature Root
    #
    # This handles cases where the manifest contains only:
    # DP99_seg_0000.npy
    # or an unexpected subdirectory.
    # --------------------------------------------------------
    basename = os.path.basename(
        normalized
    )

    matches = []

    for root, dirs, files in os.walk(
        FEATURE_ROOT
    ):

        if basename in files:

            matches.append(
                os.path.join(
                    root,
                    basename
                )
            )

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:

        # Prefer a path whose relative structure
        # matches the manifest path.
        for match in matches:

            relative_match = os.path.relpath(
                match,
                FEATURE_ROOT
            )

            if relative_match.lower() == normalized.lower():
                return match

        return matches[0]

    # --------------------------------------------------------
    # 6. Nothing found
    # --------------------------------------------------------
    raise FileNotFoundError(
        "\nFeature file not found:\n"
        f"{path}\n\n"
        "Searched in:\n"
        f"1. {FEATURE_ROOT}\n"
        f"2. {DATASET_ROOT}\n"
        f"3. {PROJECT_ROOT}\n"
        f"4. Recursive search under {FEATURE_ROOT}"
    )


# ============================================================
# LOAD SINGLE LOG-MEL FEATURE
# ============================================================

def load_feature(
    path
):

    path = resolve_feature_path(
        path
    )

    feature = np.load(
        path
    )

    feature = np.asarray(
        feature,
        dtype=np.float32
    )

    # Expected shape:
    # (128, 63)

    if feature.shape != (
        N_MELS,
        TIME_BINS
    ):

        raise ValueError(
            f"Unexpected feature shape "
            f"{feature.shape} for:\n{path}\n"
            f"Expected: "
            f"({N_MELS}, {TIME_BINS})"
        )

    # Replace invalid values.
    feature = np.nan_to_num(
        feature,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return feature


# ============================================================
# DATASET
# ============================================================

class RecordingDataset(
    Dataset
):

    def __init__(
        self,
        groups
    ):

        self.groups = groups

    def __len__(
        self
    ):

        return len(
            self.groups
        )

    def __getitem__(
        self,
        index
    ):

        item = self.groups[
            index
        ]

        features = []

        for path in item[
            "feature_paths"
        ]:

            feature = load_feature(
                path
            )

            features.append(
                feature
            )

        features = np.stack(
            features,
            axis=0
        )

        # Shape:
        # (sequence_length, 128, 63)

        features = torch.tensor(
            features,
            dtype=torch.float32
        )

        label = torch.tensor(
            item["label"],
            dtype=torch.long
        )

        return (
            features,
            label,
            item["recording_id"]
        )


# ============================================================
# COLLATE FUNCTION
# ============================================================

def recording_collate(
    batch
):

    sequences = [
        item[0]
        for item in batch
    ]

    labels = torch.tensor(
        [
            item[1]
            for item in batch
        ],
        dtype=torch.long
    )

    recording_ids = [
        item[2]
        for item in batch
    ]

    lengths = torch.tensor(
        [
            sequence.shape[0]
            for sequence in sequences
        ],
        dtype=torch.long
    )

    max_length = int(
        lengths.max()
    )

    batch_size = len(
        sequences
    )

    padded = torch.zeros(
        (
            batch_size,
            max_length,
            N_MELS,
            TIME_BINS
        ),
        dtype=torch.float32
    )

    for i, sequence in enumerate(
        sequences
    ):

        length = sequence.shape[0]

        padded[
            i,
            :length
        ] = sequence

    mask = torch.zeros(
        (
            batch_size,
            max_length
        ),
        dtype=torch.bool
    )

    for i, length in enumerate(
        lengths
    ):

        mask[
            i,
            :length
        ] = True

    return (
        padded,
        labels,
        lengths,
        mask,
        recording_ids
    )


# ============================================================
# DATA LOADERS
# ============================================================

train_dataset = RecordingDataset(
    train_groups
)

val_dataset = RecordingDataset(
    val_groups
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    collate_fn=recording_collate
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    collate_fn=recording_collate
)


# ============================================================
# CNN ENCODER
# ============================================================

class LungBeatCNNEncoder(
    nn.Module
):

    def __init__(
        self
    ):

        super().__init__()

        self.cnn = nn.Sequential(

            nn.Conv2d(
                1,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(
                32
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.MaxPool2d(
                2
            ),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(
                64
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.MaxPool2d(
                2
            ),

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(
                128
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.MaxPool2d(
                2
            )
        )

        # Input:
        # 128 x 63
        #
        # After 3 pools:
        # 16 x 7
        #
        # 128 * 16 * 7 = 14336

        self.pool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        self.projection = nn.Linear(
            128,
            256
        )

    def forward(
        self,
        x
    ):

        x = self.cnn(
            x
        )

        x = self.pool(
            x
        )

        x = torch.flatten(
            x,
            1
        )

        x = self.projection(
            x
        )

        return x


# ============================================================
# TEMPORAL ATTENTION
# ============================================================

class TemporalAttention(
    nn.Module
):

    def __init__(
        self,
        feature_size
    ):

        super().__init__()

        self.attention = nn.Sequential(

            nn.Linear(
                feature_size,
                128
            ),

            nn.Tanh(),

            nn.Linear(
                128,
                1
            )
        )

    def forward(
        self,
        x,
        mask
    ):

        # x:
        # batch x time x feature

        scores = self.attention(
            x
        ).squeeze(
            -1
        )

        # Mask padding.
        scores = scores.masked_fill(
            ~mask,
            -1e9
        )

        weights = torch.softmax(
            scores,
            dim=1
        )

        context = torch.sum(
            x
            *
            weights.unsqueeze(-1),
            dim=1
        )

        return (
            context,
            weights
        )


# ============================================================
# COMPLETE MODEL
# ============================================================

class RecordingTemporalCNNBiLSTM(
    nn.Module
):

    def __init__(
        self,
        hidden_size=128
    ):

        super().__init__()

        self.encoder = LungBeatCNNEncoder()

        self.bilstm = nn.LSTM(

            input_size=256,

            hidden_size=hidden_size,

            num_layers=NUM_LSTM_LAYERS,

            batch_first=True,

            dropout=0.3,

            bidirectional=True
        )

        temporal_features = (
            hidden_size * 2
        )

        self.attention = TemporalAttention(
            temporal_features
        )

        self.dropout = nn.Dropout(
            DROPOUT
        )

        self.classifier = nn.Linear(
            temporal_features,
            2
        )

    def forward(
        self,
        x,
        lengths,
        mask
    ):

        batch_size = x.shape[0]

        sequence_length = x.shape[1]

        # ----------------------------------------------------
        # Flatten LungBeat dimension
        # ----------------------------------------------------

        x = x.reshape(
            batch_size * sequence_length,
            1,
            N_MELS,
            TIME_BINS
        )

        # ----------------------------------------------------
        # CNN feature extraction
        # ----------------------------------------------------

        x = self.encoder(
            x
        )

        # ----------------------------------------------------
        # Restore temporal dimension
        # ----------------------------------------------------

        x = x.reshape(
            batch_size,
            sequence_length,
            256
        )

        # ----------------------------------------------------
        # BiLSTM
        # ----------------------------------------------------

        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_output, _ = self.bilstm(
            packed
        )

        x, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=sequence_length
        )

        # ----------------------------------------------------
        # Temporal attention
        # ----------------------------------------------------

        context, attention_weights = self.attention(
            x,
            mask
        )

        # ----------------------------------------------------
        # Recording-level classifier
        # ----------------------------------------------------

        context = self.dropout(
            context
        )

        logits = self.classifier(
            context
        )

        return (
            logits,
            attention_weights
        )


# ============================================================
# MODEL
# ============================================================

model = RecordingTemporalCNNBiLSTM(
    hidden_size=HIDDEN_SIZE
).to(
    DEVICE
)


print()
print("=" * 75)
print("MODEL")
print("=" * 75)

print()
print(model)


# ============================================================
# CLASS WEIGHTS
# ============================================================

train_labels = np.array(
    [
        item["label"]
        for item in train_groups
    ]
)

class_counts = np.bincount(
    train_labels,
    minlength=2
)

total = class_counts.sum()

class_weights = (
    total
    /
    (
        2.0
        *
        class_counts
    )
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)


print()
print("Recording-level Class Weights:")

print(
    f"Normal              : "
    f"{class_weights[0].item():.4f}"
)

print(
    f"Pleural_abnormality : "
    f"{class_weights[1].item():.4f}"
)


# ============================================================
# LOSS / OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=4
)


# ============================================================
# TRAINING HISTORY
# ============================================================

history = []

best_val_accuracy = -np.inf

best_state = None

best_epoch = 0

epochs_without_improvement = 0


# ============================================================
# TRAINING FUNCTION
# ============================================================

def run_epoch(
    model,
    loader,
    training
):

    if training:

        model.train()

    else:

        model.eval()


    total_loss = 0.0

    all_targets = []

    all_predictions = []

    all_probabilities = []


    for batch in loader:

        (
            features,
            labels,
            lengths,
            mask,
            recording_ids
        ) = batch


        features = features.to(
            DEVICE
        )

        labels = labels.to(
            DEVICE
        )

        lengths = lengths.to(
            DEVICE
        )

        mask = mask.to(
            DEVICE
        )


        if training:

            optimizer.zero_grad()


        with torch.set_grad_enabled(
            training
        ):

            logits, _ = model(
                features,
                lengths,
                mask
            )

            loss = criterion(
                logits,
                labels
            )

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0
                )

                optimizer.step()


        total_loss += (
            loss.item()
            *
            labels.size(0)
        )


        probabilities = torch.softmax(
            logits,
            dim=1
        )


        predictions = torch.argmax(
            probabilities,
            dim=1
        )


        all_targets.extend(
            labels.detach()
            .cpu()
            .numpy()
            .tolist()
        )

        all_predictions.extend(
            predictions.detach()
            .cpu()
            .numpy()
            .tolist()
        )

        all_probabilities.extend(
            probabilities.detach()
            .cpu()
            .numpy()
            .tolist()
        )


    average_loss = (
        total_loss
        /
        len(loader.dataset)
    )


    accuracy = accuracy_score(
        all_targets,
        all_predictions
    )


    balanced_accuracy = (
        balanced_accuracy_score(
            all_targets,
            all_predictions
        )
    )


    f1 = f1_score(
        all_targets,
        all_predictions,
        average="weighted",
        zero_division=0
    )


    mcc = matthews_corrcoef(
        all_targets,
        all_predictions
    )


    return (
        average_loss,
        accuracy,
        balanced_accuracy,
        f1,
        mcc,
        np.array(all_targets),
        np.array(all_predictions),
        np.array(all_probabilities)
    )


# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 75)
print("STARTING RECORDING-LEVEL TEMPORAL TRAINING")
print("=" * 75)


for epoch in range(
    1,
    NUM_EPOCHS + 1
):

    start_time = time.time()


    (
        train_loss,
        train_accuracy,
        train_balanced_accuracy,
        train_f1,
        train_mcc,
        _,
        _,
        _
    ) = run_epoch(
        model,
        train_loader,
        training=True
    )


    (
        val_loss,
        val_accuracy,
        val_balanced_accuracy,
        val_f1,
        val_mcc,
        val_targets,
        val_predictions,
        val_probabilities
    ) = run_epoch(
        model,
        val_loader,
        training=False
    )


    scheduler.step(
        val_balanced_accuracy
    )


    epoch_time = (
        time.time()
        -
        start_time
    )


    current_lr = (
        optimizer.param_groups[0]["lr"]
    )


    history.append(
        {
            "epoch":
                epoch,

            "train_loss":
                train_loss,

            "val_loss":
                val_loss,

            "train_accuracy":
                train_accuracy,

            "val_accuracy":
                val_accuracy,

            "train_balanced_accuracy":
                train_balanced_accuracy,

            "val_balanced_accuracy":
                val_balanced_accuracy,

            "train_f1":
                train_f1,

            "val_f1":
                val_f1,

            "train_mcc":
                train_mcc,

            "val_mcc":
                val_mcc,

            "learning_rate":
                current_lr,

            "time_seconds":
                epoch_time
        }
    )


    print(
        f"Epoch [{epoch:03d}/{NUM_EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Train Acc: {train_accuracy * 100:.2f}% "
        f"Val Acc: {val_accuracy * 100:.2f}% "
        f"Val Bal Acc: {val_balanced_accuracy * 100:.2f}% "
        f"Val F1: {val_f1:.4f} "
        f"Time: {epoch_time:.1f}s"
    )


    # --------------------------------------------------------
    # Model selection based on validation balanced accuracy
    # --------------------------------------------------------

    if (
        val_balanced_accuracy
        >
        best_val_accuracy
    ):

        best_val_accuracy = (
            val_balanced_accuracy
        )

        best_epoch = epoch

        best_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0


        checkpoint = {

            "model_state_dict":
                best_state,

            "epoch":
                best_epoch,

            "val_accuracy":
                val_accuracy,

            "val_balanced_accuracy":
                val_balanced_accuracy,

            "val_f1":
                val_f1,

            "val_mcc":
                val_mcc,

            "class_names":
                CLASS_NAMES,

            "n_mels":
                N_MELS,

            "time_bins":
                TIME_BINS,

            "hidden_size":
                HIDDEN_SIZE,

            "num_lstm_layers":
                NUM_LSTM_LAYERS
        }


        torch.save(
            checkpoint,
            BEST_MODEL_PATH
        )


        print(
            f"✓ Best temporal model saved "
            f"(Val Balanced Accuracy: "
            f"{val_balanced_accuracy * 100:.2f}%)"
        )


    else:

        epochs_without_improvement += 1


    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print()
        print(
            "Early stopping triggered."
        )

        break


# ============================================================
# SAVE HISTORY
# ============================================================

history_df = pd.DataFrame(
    history
)

history_df.to_csv(
    HISTORY_PATH,
    index=False
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

if best_state is None:

    raise RuntimeError(
        "No best model was saved."
    )


model.load_state_dict(
    best_state
)

model.eval()


# ============================================================
# FINAL VALIDATION INFERENCE
# ============================================================

(
    final_val_loss,
    final_val_accuracy,
    final_val_balanced_accuracy,
    final_val_f1,
    final_val_mcc,
    final_targets,
    final_predictions,
    final_probabilities
) = run_epoch(
    model,
    val_loader,
    training=False
)


# ============================================================
# VALIDATION METRICS
# ============================================================

final_kappa = cohen_kappa_score(
    final_targets,
    final_predictions
)


cm = confusion_matrix(
    final_targets,
    final_predictions,
    labels=[0, 1]
)


print()
print("=" * 75)
print("BEST RECORDING-LEVEL VALIDATION RESULTS")
print("=" * 75)

print()
print(
    "Best Epoch              :",
    best_epoch
)

print(
    "Validation Accuracy     :",
    f"{final_val_accuracy * 100:.2f}%"
)

print(
    "Balanced Accuracy       :",
    f"{final_val_balanced_accuracy * 100:.2f}%"
)

print(
    "Weighted F1             :",
    f"{final_val_f1:.4f}"
)

print(
    "MCC                     :",
    f"{final_val_mcc:.4f}"
)

print(
    "Cohen Kappa             :",
    f"{final_kappa:.4f}"
)


print()
print(
    "Validation Confusion Matrix:"
)

print(
    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )
)


print()
print(
    "Validation Classification Report:"
)

print(
    classification_report(
        final_targets,
        final_predictions,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )
)


# ============================================================
# SAVE VALIDATION PREDICTIONS
# ============================================================

validation_recordings = [
    item["recording_id"]
    for item in val_groups
]


validation_labels = [
    CLASS_NAMES[
        value
    ]
    for value in final_targets
]


validation_predictions = [
    CLASS_NAMES[
        value
    ]
    for value in final_predictions
]


validation_results = pd.DataFrame(
    {
        "recording_id":
            validation_recordings,

        "true_index":
            final_targets,

        "true_label":
            validation_labels,

        "predicted_index":
            final_predictions,

        "predicted_label":
            validation_predictions,

        "prob_normal":
            final_probabilities[:, 0],

        "prob_pleural_abnormality":
            final_probabilities[:, 1]
    }
)


validation_results.to_csv(
    VALIDATION_RESULTS_PATH,
    index=False
)


# ============================================================
# SAVE FINAL SUMMARY
# ============================================================

summary_path = os.path.join(
    RESULT_ROOT,
    "recording_temporal_cnn_bilstm_summary.csv"
)


summary = pd.DataFrame(
    [
        {
            "best_epoch":
                best_epoch,

            "validation_accuracy":
                final_val_accuracy,

            "validation_balanced_accuracy":
                final_val_balanced_accuracy,

            "validation_f1":
                final_val_f1,

            "validation_MCC":
                final_val_mcc,

            "validation_cohen_kappa":
                final_kappa,

            "training_recordings":
                len(train_groups),

            "validation_recordings":
                len(val_groups),

            "batch_size":
                BATCH_SIZE,

            "learning_rate":
                LEARNING_RATE,

            "hidden_size":
                HIDDEN_SIZE,

            "lstm_layers":
                NUM_LSTM_LAYERS,

            "window_seconds":
                2.0,

            "stride_seconds":
                1.0
        }
    ]
)


summary.to_csv(
    summary_path,
    index=False
)


# ============================================================
# COMPLETION
# ============================================================

print()
print("=" * 75)
print("RECORDING-LEVEL TEMPORAL TRAINING COMPLETED")
print("=" * 75)

print()
print(
    "Best Validation Balanced Accuracy :",
    f"{best_val_accuracy * 100:.2f}%"
)

print(
    "Best Epoch :",
    best_epoch
)

print()
print(
    "Best Model:"
)

print(
    BEST_MODEL_PATH
)

print()
print(
    "Training History:"
)

print(
    HISTORY_PATH
)

print()
print(
    "Validation Predictions:"
)

print(
    VALIDATION_RESULTS_PATH
)

print()
print(
    "Summary:"
)

print(
    summary_path
)

print()
print(
    "IMPORTANT:"
)

print(
    "The test set has NOT been used."
)

print(
    "Model selection was performed using "
    "validation recording-level balanced accuracy."
)

print(
    "Do NOT evaluate or tune against the test set "
    "until this model is finalized."
)