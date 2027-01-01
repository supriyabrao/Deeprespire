from pathlib import Path
import random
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
    classification_report,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

FEATURE_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "restrictive"
    / "logmel_features"
)

MODEL_ROOT = (
    PROJECT_ROOT
    / "models"
    / "restrictive"
    / "CNN_BiLSTM"
)

RESULT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "Restrictive"
    / "CNN_BiLSTM"
)

MODEL_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# TRAINING PARAMETERS
# ============================================================

SEED = 42

EPOCHS = 50

BATCH_SIZE = 8

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-4

PATIENCE = 10

NUM_WORKERS = 0

N_MELS = 64

TIME_BINS = 126

CNN_FEATURES = 128

LSTM_HIDDEN = 128

LSTM_LAYERS = 1

DROPOUT = 0.35

NUM_CLASSES = 2

CLASS_NAMES = [
    "Normal",
    "Fibrosis"
]


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


set_seed(SEED)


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

print("=" * 80)
print("RESTRICTIVE LUNG FIBROSIS")
print("RECORDING-LEVEL CNN-BiLSTM BASELINE")
print("=" * 80)

print("\nProject Root:")
print(PROJECT_ROOT)

print("\nFeature Root:")
print(FEATURE_ROOT)

print("\nModel Root:")
print(MODEL_ROOT)

print("\nResult Root:")
print(RESULT_ROOT)

print("\nDevice:")
print(DEVICE)

print("\nConfiguration:")
print("Epochs        :", EPOCHS)
print("Batch size    :", BATCH_SIZE)
print("Learning rate :", LEARNING_RATE)
print("Weight decay  :", WEIGHT_DECAY)
print("Patience      :", PATIENCE)
print("Mel bands     :", N_MELS)
print("Time bins     :", TIME_BINS)
print("CNN features  :", CNN_FEATURES)
print("LSTM hidden   :", LSTM_HIDDEN)


# ============================================================
# MANIFEST LOADING
# ============================================================

def load_manifest(
    fold,
    split
):

    path = (
        FEATURE_ROOT
        / f"fold_{fold}"
        / split
        / f"{split}_logmel_manifest.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Manifest not found:\n{path}"
        )

    df = pd.read_csv(
        path
    )

    required = [
        "fold",
        "split",
        "subject_id",
        "recording_id",
        "target",
        "lungbeat_index",
        "feature_path"
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns in {path}: "
            f"{missing}"
        )

    return df


# ============================================================
# BUILD RECORDING TABLE
# ============================================================

def build_recordings(
    manifest
):

    records = []

    grouped = manifest.groupby(
        [
            "subject_id",
            "recording_id"
        ],
        sort=False
    )

    for (
        subject_id,
        recording_id
    ), group in grouped:

        group = group.sort_values(
            "lungbeat_index"
        )

        labels = (
            group["target"]
            .astype(str)
            .unique()
        )

        if len(labels) != 1:

            raise ValueError(
                "Recording contains multiple "
                f"targets: {recording_id}"
            )

        target = labels[0]

        if target == "Normal":

            label = 0

        elif target == "Fibrosis":

            label = 1

        else:

            raise ValueError(
                f"Unexpected target: {target}"
            )

        records.append(
            {
                "subject_id":
                    str(subject_id),

                "recording_id":
                    str(recording_id),

                "target":
                    target,

                "label":
                    label,

                "feature_paths":
                    group[
                        "feature_path"
                    ].tolist(),

                "lungbeat_indices":
                    group[
                        "lungbeat_index"
                    ]
                    .astype(int)
                    .tolist(),

                "num_lungbeats":
                    len(group)
            }
        )

    return pd.DataFrame(
        records
    )


# ============================================================
# VERIFY RECORDING STRUCTURE
# ============================================================

def verify_recordings(
    recording_df,
    split_name
):

    if recording_df.empty:

        raise ValueError(
            f"{split_name} contains no recordings."
        )

    invalid_lengths = (
        recording_df[
            "num_lungbeats"
        ] <= 0
    )

    if invalid_lengths.any():

        raise ValueError(
            f"{split_name} contains recordings "
            "with zero LungBeats."
        )

    print(
        f"\n{split_name} sequence statistics:"
    )

    print(
        recording_df[
            "num_lungbeats"
        ]
        .describe()
        .to_string()
    )

    print(
        f"\n{split_name} recording distribution:"
    )

    print(
        recording_df[
            "target"
        ]
        .value_counts()
        .to_string()
    )


# ============================================================
# RECORDING DATASET
# ============================================================

class RecordingDataset(
    Dataset
):

    def __init__(
        self,
        recording_df
    ):

        self.df = (
            recording_df
            .reset_index(drop=True)
        )

    def __len__(self):

        return len(self.df)

    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[
            index
        ]

        feature_paths = (
            row["feature_paths"]
        )

        sequence = []

        for feature_path in feature_paths:

            feature = np.load(
                feature_path
            ).astype(
                np.float32
            )

            if feature.shape != (
                N_MELS,
                TIME_BINS
            ):

                raise ValueError(
                    "\nUnexpected feature shape:"
                    f"\n{feature.shape}"
                    f"\nExpected:"
                    f"\n{(N_MELS, TIME_BINS)}"
                    f"\nPath:"
                    f"\n{feature_path}"
                )

            feature = np.nan_to_num(
                feature,
                nan=0.0,
                posinf=0.0,
                neginf=0.0
            )

            sequence.append(
                feature
            )

        sequence = np.stack(
            sequence,
            axis=0
        )

        sequence = torch.from_numpy(
            sequence
        )

        label = torch.tensor(
            int(row["label"]),
            dtype=torch.long
        )

        return (
            sequence,
            label,
            str(row["subject_id"]),
            str(row["recording_id"])
        )


# ============================================================
# VARIABLE-LENGTH COLLATE FUNCTION
# ============================================================

def recording_collate_fn(
    batch
):

    sequences = []

    labels = []

    subjects = []

    recordings = []

    lengths = []

    # --------------------------------------------------------
    # Collect sequences
    # --------------------------------------------------------

    for (
        sequence,
        label,
        subject,
        recording
    ) in batch:

        sequences.append(
            sequence
        )

        labels.append(
            label
        )

        subjects.append(
            subject
        )

        recordings.append(
            recording
        )

        lengths.append(
            sequence.shape[0]
        )

    # --------------------------------------------------------
    # Sort by sequence length
    #
    # This is not strictly required because
    # enforce_sorted=False is used below, but sorting
    # makes the batch structure easier to inspect.
    # --------------------------------------------------------

    order = sorted(
        range(len(lengths)),
        key=lambda i: lengths[i],
        reverse=True
    )

    sequences = [
        sequences[i]
        for i in order
    ]

    labels = [
        labels[i]
        for i in order
    ]

    subjects = [
        subjects[i]
        for i in order
    ]

    recordings = [
        recordings[i]
        for i in order
    ]

    lengths = [
        lengths[i]
        for i in order
    ]

    # --------------------------------------------------------
    # Maximum sequence length in this batch
    # --------------------------------------------------------

    max_length = max(
        lengths
    )

    batch_size = len(
        sequences
    )

    # --------------------------------------------------------
    # Zero padding
    #
    # [batch, max_length, 64, 126]
    # --------------------------------------------------------

    padded = torch.zeros(
        (
            batch_size,
            max_length,
            N_MELS,
            TIME_BINS
        ),
        dtype=torch.float32
    )

    # --------------------------------------------------------
    # Copy real LungBeats into padded tensor
    # --------------------------------------------------------

    for i, sequence in enumerate(
        sequences
    ):

        sequence_length = (
            sequence.shape[0]
        )

        padded[
            i,
            :sequence_length
        ] = sequence

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    labels = torch.stack(
        labels
    )

    # --------------------------------------------------------
    # Sequence lengths
    # --------------------------------------------------------

    lengths = torch.tensor(
        lengths,
        dtype=torch.long
    )

    return (
        padded,
        labels,
        lengths,
        subjects,
        recordings
    )


# ============================================================
# CNN ENCODER
# ============================================================

class CNNEncoder(
    nn.Module
):

    def __init__(
        self
    ):

        super().__init__()

        self.network = nn.Sequential(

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

            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )

    def forward(
        self,
        x
    ):

        return (
            self.network(
                x
            )
            .flatten(
                1
            )
        )


# ============================================================
# CNN-BiLSTM MODEL
# ============================================================

class RestrictiveCNNBiLSTM(
    nn.Module
):

    def __init__(
        self
    ):

        super().__init__()

        self.encoder = CNNEncoder()

        self.lstm = nn.LSTM(
            input_size=CNN_FEATURES,
            hidden_size=LSTM_HIDDEN,
            num_layers=LSTM_LAYERS,
            batch_first=True,
            bidirectional=True,
            dropout=0.0
        )

        self.classifier = nn.Sequential(

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                LSTM_HIDDEN * 2,
                128
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Dropout(
                0.25
            ),

            nn.Linear(
                128,
                NUM_CLASSES
            )
        )

    def forward(
        self,
        x,
        lengths
    ):

        # ====================================================
        # Input
        #
        # x =
        # [batch, sequence, 64, 126]
        # ====================================================

        batch_size = x.size(
            0
        )

        sequence_length = x.size(
            1
        )

        # ====================================================
        # CNN
        #
        # Convert each LungBeat into a CNN feature vector.
        # ====================================================

        x = x.reshape(
            batch_size * sequence_length,
            1,
            N_MELS,
            TIME_BINS
        )

        features = self.encoder(
            x
        )

        # ====================================================
        # Reshape for LSTM
        #
        # [batch, sequence, CNN_FEATURES]
        # ====================================================

        features = features.reshape(
            batch_size,
            sequence_length,
            CNN_FEATURES
        )

        # ====================================================
        # PACK VARIABLE-LENGTH SEQUENCES
        # ====================================================

        packed = (
            nn.utils.rnn.pack_padded_sequence(
                features,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=True
            )
        )

        packed_output, _ = self.lstm(
            packed
        )

        # ====================================================
        # UNPACK
        # ====================================================

        output, _ = (
            nn.utils.rnn.pad_packed_sequence(
                packed_output,
                batch_first=True,
                total_length=sequence_length
            )
        )

        # ====================================================
        # MASKED TEMPORAL MEAN
        # ====================================================

        time_indices = torch.arange(
            sequence_length,
            device=x.device
        )

        mask = (
            time_indices
            .unsqueeze(0)
            <
            lengths
            .to(x.device)
            .unsqueeze(1)
        )

        mask = mask.unsqueeze(
            -1
        ).float()

        masked_output = (
            output * mask
        )

        summed_output = (
            masked_output.sum(
                dim=1
            )
        )

        denominator = (
            lengths
            .to(x.device)
            .float()
            .unsqueeze(1)
        )

        temporal_features = (
            summed_output
            / denominator
        )

        # ====================================================
        # CLASSIFICATION
        # ====================================================

        logits = self.classifier(
            temporal_features
        )

        return logits


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(
    train_df
):

    counts = (
        train_df[
            "label"
        ]
        .value_counts()
        .to_dict()
    )

    normal_count = int(
        counts.get(
            0,
            0
        )
    )

    fibrosis_count = int(
        counts.get(
            1,
            0
        )
    )

    if (
        normal_count == 0
        or fibrosis_count == 0
    ):

        raise ValueError(
            "Both Normal and Fibrosis "
            "must be present in training."
        )

    total = (
        normal_count
        + fibrosis_count
    )

    weight_normal = (
        total
        / (
            2 * normal_count
        )
    )

    weight_fibrosis = (
        total
        / (
            2 * fibrosis_count
        )
    )

    weights = torch.tensor(
        [
            weight_normal,
            weight_fibrosis
        ],
        dtype=torch.float32,
        device=DEVICE
    )

    return weights


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_prob
):

    metrics = {}

    metrics[
        "accuracy"
    ] = accuracy_score(
        y_true,
        y_pred
    )

    metrics[
        "balanced_accuracy"
    ] = balanced_accuracy_score(
        y_true,
        y_pred
    )

    metrics[
        "precision"
    ] = precision_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    metrics[
        "recall"
    ] = recall_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    metrics[
        "f1"
    ] = f1_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    metrics[
        "mcc"
    ] = matthews_corrcoef(
        y_true,
        y_pred
    )

    metrics[
        "cohen_kappa"
    ] = cohen_kappa_score(
        y_true,
        y_pred
    )

    if len(
        np.unique(y_true)
    ) == 2:

        metrics[
            "roc_auc"
        ] = roc_auc_score(
            y_true,
            y_prob
        )

    else:

        metrics[
            "roc_auc"
        ] = np.nan

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = (
        cm.ravel()
    )

    metrics[
        "normal_specificity"
    ] = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    metrics[
        "fibrosis_sensitivity"
    ] = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    metrics["tn"] = int(
        tn
    )

    metrics["fp"] = int(
        fp
    )

    metrics["fn"] = int(
        fn
    )

    metrics["tp"] = int(
        tp
    )

    return metrics


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0

    y_true = []

    y_pred = []

    for batch in loader:

        (
            x,
            y,
            lengths,
            _,
            _
        ) = batch

        x = x.to(
            DEVICE
        )

        y = y.to(
            DEVICE
        )

        lengths = lengths.to(
            DEVICE
        )

        optimizer.zero_grad()

        logits = model(
            x,
            lengths
        )

        loss = criterion(
            logits,
            y
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        total_loss += (
            loss.item()
            * x.size(0)
        )

        predictions = (
            torch.argmax(
                logits,
                dim=1
            )
        )

        y_true.extend(
            y.detach()
            .cpu()
            .numpy()
        )

        y_pred.extend(
            predictions.detach()
            .cpu()
            .numpy()
        )

    average_loss = (
        total_loss
        / len(loader.dataset)
    )

    metrics = calculate_metrics(
        np.asarray(
            y_true
        ),
        np.asarray(
            y_pred
        ),
        np.asarray(
            y_pred
        )
    )

    return (
        average_loss,
        metrics
    )


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0

    y_true = []

    y_pred = []

    y_prob = []

    rows = []

    for batch in loader:

        (
            x,
            y,
            lengths,
            subjects,
            recordings
        ) = batch

        x = x.to(
            DEVICE
        )

        y = y.to(
            DEVICE
        )

        lengths = lengths.to(
            DEVICE
        )

        logits = model(
            x,
            lengths
        )

        loss = criterion(
            logits,
            y
        )

        total_loss += (
            loss.item()
            * x.size(0)
        )

        probabilities = (
            torch.softmax(
                logits,
                dim=1
            )
        )

        predictions = (
            torch.argmax(
                probabilities,
                dim=1
            )
        )

        true_values = (
            y.cpu()
            .numpy()
        )

        predicted_values = (
            predictions.cpu()
            .numpy()
        )

        fibrosis_probabilities = (
            probabilities[
                :,
                1
            ]
            .cpu()
            .numpy()
        )

        y_true.extend(
            true_values
        )

        y_pred.extend(
            predicted_values
        )

        y_prob.extend(
            fibrosis_probabilities
        )

        for i in range(
            len(subjects)
        ):

            rows.append(
                {
                    "subject_id":
                        subjects[i],

                    "recording_id":
                        recordings[i],

                    "true_label":
                        int(
                            true_values[i]
                        ),

                    "predicted_label":
                        int(
                            predicted_values[i]
                        ),

                    "prob_fibrosis":
                        float(
                            fibrosis_probabilities[i]
                        ),

                    "sequence_length":
                        int(
                            lengths[i]
                            .item()
                        )
                }
            )

    average_loss = (
        total_loss
        / len(loader.dataset)
    )

    y_true = np.asarray(
        y_true
    )

    y_pred = np.asarray(
        y_pred
    )

    y_prob = np.asarray(
        y_prob
    )

    metrics = calculate_metrics(
        y_true,
        y_pred,
        y_prob
    )

    predictions = pd.DataFrame(
        rows
    )

    return (
        average_loss,
        metrics,
        predictions
    )


# ============================================================
# SUBJECT LEAKAGE CHECK
# ============================================================

def verify_subject_separation(
    train_df,
    val_df,
    test_df
):

    train_subjects = set(
        train_df[
            "subject_id"
        ]
        .astype(str)
    )

    val_subjects = set(
        val_df[
            "subject_id"
        ]
        .astype(str)
    )

    test_subjects = set(
        test_df[
            "subject_id"
        ]
        .astype(str)
    )

    train_val_overlap = (
        train_subjects
        & val_subjects
    )

    train_test_overlap = (
        train_subjects
        & test_subjects
    )

    val_test_overlap = (
        val_subjects
        & test_subjects
    )

    if train_val_overlap:

        raise RuntimeError(
            "TRAIN/VALIDATION subject leakage: "
            f"{train_val_overlap}"
        )

    if train_test_overlap:

        raise RuntimeError(
            "TRAIN/TEST subject leakage: "
            f"{train_test_overlap}"
        )

    if val_test_overlap:

        raise RuntimeError(
            "VALIDATION/TEST subject leakage: "
            f"{val_test_overlap}"
        )

    print(
        "\nSubject-level leakage check: PASSED"
    )


# ============================================================
# TRAIN ONE FOLD
# ============================================================

def train_fold(
    fold
):

    print("\n")
    print("=" * 80)
    print(
        f"FOLD {fold}"
    )
    print("=" * 80)

    # --------------------------------------------------------
    # Load manifests
    # --------------------------------------------------------

    train_manifest = load_manifest(
        fold,
        "train"
    )

    val_manifest = load_manifest(
        fold,
        "validation"
    )

    test_manifest = load_manifest(
        fold,
        "test"
    )

    # --------------------------------------------------------
    # Convert LungBeat manifests to recording sequences
    # --------------------------------------------------------

    train_df = build_recordings(
        train_manifest
    )

    val_df = build_recordings(
        val_manifest
    )

    test_df = build_recordings(
        test_manifest
    )

    print("\nRecording counts:")

    print(
        "Train      :",
        len(train_df)
    )

    print(
        "Validation :",
        len(val_df)
    )

    print(
        "Test       :",
        len(test_df)
    )

    # --------------------------------------------------------
    # Subject leakage check
    # --------------------------------------------------------

    verify_subject_separation(
        train_df,
        val_df,
        test_df
    )

    # --------------------------------------------------------
    # Verify sequence structure
    # --------------------------------------------------------

    verify_recordings(
        train_df,
        "Training"
    )

    verify_recordings(
        val_df,
        "Validation"
    )

    verify_recordings(
        test_df,
        "Test"
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset = RecordingDataset(
        train_df
    )

    val_dataset = RecordingDataset(
        val_df
    )

    test_dataset = RecordingDataset(
        test_df
    )

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=recording_collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=recording_collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=recording_collate_fn
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = (
        RestrictiveCNNBiLSTM()
        .to(DEVICE)
    )

    print("\nModel:")
    print(model)

    # --------------------------------------------------------
    # Class weights
    # --------------------------------------------------------

    class_weights = (
        calculate_class_weights(
            train_df
        )
    )

    print(
        "\nRecording-level class weights:"
    )

    print(
        "Normal   :",
        float(
            class_weights[0]
        )
    )

    print(
        "Fibrosis :",
        float(
            class_weights[1]
        )
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=3
        )
    )

    # --------------------------------------------------------
    # Output directories
    # --------------------------------------------------------

    fold_model_dir = (
        MODEL_ROOT
        / f"fold_{fold}"
    )

    fold_result_dir = (
        RESULT_ROOT
        / f"fold_{fold}"
    )

    fold_model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    fold_result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_model_path = (
        fold_model_dir
        / "best_restrictive_cnn_bilstm.pth"
    )

    # --------------------------------------------------------
    # Training state
    # --------------------------------------------------------

    history = []

    best_val_ba = -np.inf

    best_epoch = 0

    patience_counter = 0

    # ========================================================
    # TRAINING
    # ========================================================

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        (
            train_loss,
            train_metrics
        ) = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        (
            val_loss,
            val_metrics,
            _
        ) = evaluate(
            model,
            val_loader,
            criterion
        )

        val_ba = (
            val_metrics[
                "balanced_accuracy"
            ]
        )

        scheduler.step(
            val_ba
        )

        learning_rate = (
            optimizer
            .param_groups[
                0
            ][
                "lr"
            ]
        )

        history.append(
            {
                "epoch":
                    epoch,

                "train_loss":
                    train_loss,

                "train_accuracy":
                    train_metrics[
                        "accuracy"
                    ],

                "train_balanced_accuracy":
                    train_metrics[
                        "balanced_accuracy"
                    ],

                "val_loss":
                    val_loss,

                "val_accuracy":
                    val_metrics[
                        "accuracy"
                    ],

                "val_balanced_accuracy":
                    val_metrics[
                        "balanced_accuracy"
                    ],

                "val_precision":
                    val_metrics[
                        "precision"
                    ],

                "val_recall":
                    val_metrics[
                        "recall"
                    ],

                "val_f1":
                    val_metrics[
                        "f1"
                    ],

                "val_mcc":
                    val_metrics[
                        "mcc"
                    ],

                "val_roc_auc":
                    val_metrics[
                        "roc_auc"
                    ],

                "learning_rate":
                    learning_rate
            }
        )

        print(
            f"Epoch "
            f"{epoch:03d}/{EPOCHS} | "
            f"Train Loss "
            f"{train_loss:.4f} | "
            f"Train BA "
            f"{train_metrics['balanced_accuracy']:.4f} | "
            f"Val Loss "
            f"{val_loss:.4f} | "
            f"Val BA "
            f"{val_ba:.4f} | "
            f"Val F1 "
            f"{val_metrics['f1']:.4f}"
        )

        # ----------------------------------------------------
        # Save best validation model
        # ----------------------------------------------------

        if val_ba > best_val_ba:

            best_val_ba = val_ba

            best_epoch = epoch

            patience_counter = 0

            torch.save(
                {
                    "fold":
                        fold,

                    "epoch":
                        epoch,

                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "best_val_balanced_accuracy":
                        best_val_ba,

                    "class_weights":
                        class_weights.cpu()
                        .numpy()
                        .tolist()
                },
                best_model_path
            )

            print(
                "    BEST MODEL SAVED"
            )

        else:

            patience_counter += 1

            if (
                patience_counter
                >= PATIENCE
            ):

                print(
                    "    Early stopping."
                )

                break

    # ========================================================
    # SAVE TRAINING HISTORY
    # ========================================================

    history_df = pd.DataFrame(
        history
    )

    history_df.to_csv(
        fold_result_dir
        / "training_history.csv",
        index=False
    )

    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

    checkpoint = torch.load(
        best_model_path,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    (
        final_val_loss,
        final_val_metrics,
        final_val_predictions
    ) = evaluate(
        model,
        val_loader,
        criterion
    )

    # ========================================================
    # FINAL TEST
    # ========================================================

    (
        test_loss,
        test_metrics,
        test_predictions
    ) = evaluate(
        model,
        test_loader,
        criterion
    )

    # ========================================================
    # SAVE PREDICTIONS
    # ========================================================

    final_val_predictions.to_csv(
        fold_result_dir
        / "validation_recording_predictions.csv",
        index=False
    )

    test_predictions.to_csv(
        fold_result_dir
        / "test_recording_predictions.csv",
        index=False
    )

    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

    report = classification_report(
        test_predictions[
            "true_label"
        ],
        test_predictions[
            "predicted_label"
        ],
        labels=[0, 1],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    with open(
        fold_result_dir
        / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            report
        )

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(
        test_predictions[
            "true_label"
        ],
        test_predictions[
            "predicted_label"
        ],
        labels=[0, 1]
    )

    cm_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    cm_df.to_csv(
        fold_result_dir
        / "confusion_matrix.csv"
    )

    # ========================================================
    # METRICS
    # ========================================================

    result = {

        "model":
            "CNN-BiLSTM",

        "evaluation_level":
            "Recording",

        "fold":
            fold,

        "best_epoch":
            best_epoch,

        "best_validation_balanced_accuracy":
            best_val_ba,

        "test_samples":
            len(test_df),

        "test_accuracy":
            test_metrics[
                "accuracy"
            ],

        "test_balanced_accuracy":
            test_metrics[
                "balanced_accuracy"
            ],

        "test_precision":
            test_metrics[
                "precision"
            ],

        "test_recall":
            test_metrics[
                "recall"
            ],

        "test_f1":
            test_metrics[
                "f1"
            ],

        "test_mcc":
            test_metrics[
                "mcc"
            ],

        "test_cohen_kappa":
            test_metrics[
                "cohen_kappa"
            ],

        "test_roc_auc":
            test_metrics[
                "roc_auc"
            ],

        "test_normal_specificity":
            test_metrics[
                "normal_specificity"
            ],

        "test_fibrosis_sensitivity":
            test_metrics[
                "fibrosis_sensitivity"
            ],

        "test_tn":
            test_metrics[
                "tn"
            ],

        "test_fp":
            test_metrics[
                "fp"
            ],

        "test_fn":
            test_metrics[
                "fn"
            ],

        "test_tp":
            test_metrics[
                "tp"
            ],

        "test_loss":
            test_loss
    }

    pd.DataFrame(
        [result]
    ).to_csv(
        fold_result_dir
        / "test_metrics.csv",
        index=False
    )

    # ========================================================
    # PRINT FINAL FOLD RESULT
    # ========================================================

    print("\n")
    print("-" * 80)
    print(
        f"FOLD {fold} FINAL RECORDING TEST RESULT"
    )
    print("-" * 80)

    print(
        "Best epoch          :",
        best_epoch
    )

    print(
        "Validation BA       :",
        f"{best_val_ba:.4f}"
    )

    print(
        "Test samples        :",
        len(test_df)
    )

    print(
        "Test Accuracy       :",
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        "Test Balanced Acc.  :",
        f"{test_metrics['balanced_accuracy']:.4f}"
    )

    print(
        "Test Precision      :",
        f"{test_metrics['precision']:.4f}"
    )

    print(
        "Test Recall         :",
        f"{test_metrics['recall']:.4f}"
    )

    print(
        "Test F1             :",
        f"{test_metrics['f1']:.4f}"
    )

    print(
        "Test MCC            :",
        f"{test_metrics['mcc']:.4f}"
    )

    print(
        "Test Cohen Kappa    :",
        f"{test_metrics['cohen_kappa']:.4f}"
    )

    print(
        "Test ROC-AUC        :",
        f"{test_metrics['roc_auc']:.4f}"
    )

    print(
        "Normal Specificity  :",
        f"{test_metrics['normal_specificity']:.4f}"
    )

    print(
        "Fibrosis Sensitivity:",
        f"{test_metrics['fibrosis_sensitivity']:.4f}"
    )

    print(
        "Confusion Matrix:"
    )

    print(
        cm_df
    )

    return result


# ============================================================
# RUN ALL FOUR FOLDS
# ============================================================

all_results = []

for fold in range(
    1,
    5
):

    result = train_fold(
        fold
    )

    all_results.append(
        result
    )


# ============================================================
# CROSS-FOLD RESULTS
# ============================================================

results_df = pd.DataFrame(
    all_results
)

results_path = (
    RESULT_ROOT
    / "restrictive_cnn_bilstm_loso_metrics.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ============================================================
# CROSS-FOLD SUMMARY
# ============================================================

metric_columns = [
    "test_accuracy",
    "test_balanced_accuracy",
    "test_precision",
    "test_recall",
    "test_f1",
    "test_mcc",
    "test_cohen_kappa",
    "test_roc_auc",
    "test_normal_specificity",
    "test_fibrosis_sensitivity"
]

summary_rows = []

for metric in metric_columns:

    values = (
        results_df[
            metric
        ]
        .astype(float)
    )

    summary_rows.append(
        {
            "metric":
                metric,

            "mean":
                values.mean(),

            "std":
                values.std(
                    ddof=1
                ),

            "minimum":
                values.min(),

            "maximum":
                values.max()
        }
    )

summary_df = pd.DataFrame(
    summary_rows
)

summary_path = (
    RESULT_ROOT
    / "restrictive_cnn_bilstm_loso_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n")
print("=" * 80)
print("RESTRICTIVE CNN-BiLSTM LOSO COMPLETED")
print("=" * 80)

print("\nFold metrics:")

print(
    results_df[
        [
            "fold",
            "test_samples",
            "test_accuracy",
            "test_balanced_accuracy",
            "test_f1",
            "test_mcc",
            "test_roc_auc",
            "test_fibrosis_sensitivity"
        ]
    ]
    .to_string(
        index=False
    )
)

print("\nCross-fold summary:")

print(
    summary_df.to_string(
        index=False
    )
)

print("\nResults:")
print(
    results_path
)

print("\nSummary:")
print(
    summary_path
)

print("\nModel directory:")
print(
    MODEL_ROOT
)

print("\n")
print("=" * 80)
print("IMPORTANT")
print("=" * 80)

print(
    "Variable-length recordings were handled using "
    "padding + packed BiLSTM sequences."
)

print(
    "No LungBeats were discarded merely because "
    "recordings had different sequence lengths."
)

print(
    "No synthetic data was used."
)

print(
    "No augmentation was used."
)

print(
    "Validation data was used for model selection."
)

print(
    "Test subjects remained completely unseen "
    "until final evaluation."
)

print(
    "Do NOT tune the model using test results."
)