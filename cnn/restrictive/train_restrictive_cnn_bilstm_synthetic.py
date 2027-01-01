from pathlib import Path
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    cohen_kappa_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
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

SYNTHETIC_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "restrictive"
    / "synthetic_logmel_features"
)

MODEL_ROOT = (
    PROJECT_ROOT
    / "models"
    / "restrictive"
    / "CNN_BiLSTM_SYNTHETIC"
)

RESULT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "Restrictive"
    / "CNN_BiLSTM_SYNTHETIC"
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
# PARAMETERS
# ============================================================

SEED = 42

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

N_MELS = 64
TIME_BINS = 126

CNN_FEATURES = 128

LSTM_HIDDEN = 64

LSTM_LAYERS = 1

NUM_CLASSES = 2

DROPOUT = 0.35

# ------------------------------------------------------------
# CNN pretraining
# ------------------------------------------------------------

CNN_EPOCHS = 30

CNN_BATCH_SIZE = 32

CNN_LR = 1e-3

CNN_WEIGHT_DECAY = 1e-4

CNN_PATIENCE = 7

# ------------------------------------------------------------
# BiLSTM training
# ------------------------------------------------------------

LSTM_EPOCHS = 50

LSTM_BATCH_SIZE = 4

LSTM_LR = 5e-4

LSTM_WEIGHT_DECAY = 1e-4

LSTM_PATIENCE = 10

NUM_WORKERS = 0

CLASS_NAMES = [
    "Normal",
    "Fibrosis"
]


# ============================================================
# SEED
# ============================================================

def set_seed(
    seed
):

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


set_seed(
    SEED
)


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("RESTRICTIVE LUNG FIBROSIS")
print("CNN-BiLSTM WITH TRAINING-ONLY SYNTHETIC FIBROSIS")
print("=" * 80)

print(
    "\nDevice:",
    DEVICE
)

print(
    "\nReal feature root:"
)

print(
    FEATURE_ROOT
)

print(
    "\nSynthetic feature root:"
)

print(
    SYNTHETIC_ROOT
)

print(
    "\nSynthetic data is used ONLY during CNN pretraining."
)

print(
    "BiLSTM sequences contain ONLY real LungBeats."
)

print(
    "Validation and test remain completely real."
)


# ============================================================
# LOAD REAL MANIFEST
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
            f"Missing columns in {path}: {missing}"
        )

    return df


# ============================================================
# LOAD SYNTHETIC MANIFEST
# ============================================================

def load_synthetic_manifest(
    fold
):

    path = (
        SYNTHETIC_ROOT
        / f"fold_{fold}"
        / "train"
        / "synthetic_fibrosis_logmel_manifest.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Synthetic manifest not found:\n{path}"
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
        "label",
        "lungbeat_index",
        "synthetic",
        "source_feature_path",
        "feature_path"
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing synthetic columns: {missing}"
        )

    # --------------------------------------------------------
    # Safety checks
    # --------------------------------------------------------

    if not (
        df["split"]
        .astype(str)
        .str.lower()
        .eq("train")
        .all()
    ):

        raise RuntimeError(
            "Synthetic manifest contains "
            "non-training samples."
        )

    if not (
        df["target"]
        .astype(str)
        .str.lower()
        .eq("fibrosis")
        .all()
    ):

        raise RuntimeError(
            "Synthetic manifest contains "
            "non-Fibrosis samples."
        )

    if not (
        df["synthetic"]
        .astype(int)
        .eq(1)
        .all()
    ):

        raise RuntimeError(
            "Synthetic manifest contains "
            "non-synthetic rows."
        )

    return df


# ============================================================
# RESOLVE FEATURE PATH
# ============================================================

def resolve_feature_path(
    path
):

    path = Path(
        str(path)
    )

    if path.is_absolute() and path.exists():

        return path

    candidates = [

        PROJECT_ROOT / path,

        FEATURE_ROOT / path,

        SYNTHETIC_ROOT / path

    ]

    for candidate in candidates:

        if candidate.exists():

            return candidate

    # --------------------------------------------------------
    # Filename fallback
    # --------------------------------------------------------

    matches = list(
        FEATURE_ROOT.rglob(
            path.name
        )
    )

    if matches:

        return matches[0]

    matches = list(
        SYNTHETIC_ROOT.rglob(
            path.name
        )
    )

    if matches:

        return matches[0]

    raise FileNotFoundError(
        f"Feature not found:\n{path}"
    )


# ============================================================
# FEATURE LOADING
# ============================================================

def load_feature(
    path
):

    path = resolve_feature_path(
        path
    )

    feature = np.load(
        path
    ).astype(
        np.float32
    )

    if feature.shape != (
        N_MELS,
        TIME_BINS
    ):

        raise ValueError(
            f"Unexpected feature shape "
            f"{feature.shape}\n"
            f"Expected "
            f"{(N_MELS, TIME_BINS)}\n"
            f"{path}"
        )

    feature = np.nan_to_num(
        feature,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return feature


# ============================================================
# CNN PRETRAINING DATASET
# ============================================================

class CNNFeatureDataset(
    Dataset
):

    def __init__(
        self,
        manifest
    ):

        self.df = (
            manifest
            .reset_index(drop=True)
        )

    def __len__(
        self
    ):

        return len(
            self.df
        )

    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[
            index
        ]

        feature = load_feature(
            row["feature_path"]
        )

        x = torch.from_numpy(
            feature
        ).unsqueeze(
            0
        )

        target = str(
            row["target"]
        )

        if target == "Normal":

            label = 0

        elif target == "Fibrosis":

            label = 1

        else:

            raise ValueError(
                f"Unknown target: {target}"
            )

        y = torch.tensor(
            label,
            dtype=torch.long
        )

        return (
            x,
            y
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
# CNN PRETRAINING MODEL
# ============================================================

class CNNClassifier(
    nn.Module
):

    def __init__(
        self
    ):

        super().__init__()

        self.encoder = CNNEncoder()

        self.classifier = nn.Sequential(

            nn.Dropout(
                0.30
            ),

            nn.Linear(
                CNN_FEATURES,
                64
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Dropout(
                0.20
            ),

            nn.Linear(
                64,
                NUM_CLASSES
            )
        )

    def forward(
        self,
        x
    ):

        features = self.encoder(
            x
        )

        logits = self.classifier(
            features
        )

        return logits


# ============================================================
# BUILD PRETRAINING MANIFEST
# ============================================================

def build_pretraining_manifest(
    fold
):

    real_train = load_manifest(
        fold,
        "train"
    )

    synthetic_train = load_synthetic_manifest(
        fold
    )

    # --------------------------------------------------------
    # Safety: real train only
    # --------------------------------------------------------

    if "split" in real_train.columns:

        if not (
            real_train["split"]
            .astype(str)
            .str.lower()
            .eq("train")
            .all()
        ):

            raise RuntimeError(
                "Real pretraining manifest "
                "contains non-training data."
            )

    # --------------------------------------------------------
    # Combine
    # --------------------------------------------------------

    real_train = real_train.copy()

    real_train[
        "synthetic"
    ] = 0

    synthetic_train = synthetic_train.copy()

    combined = pd.concat(
        [
            real_train[
                [
                    "subject_id",
                    "recording_id",
                    "target",
                    "lungbeat_index",
                    "feature_path",
                    "synthetic"
                ]
            ],
            synthetic_train[
                [
                    "subject_id",
                    "recording_id",
                    "target",
                    "lungbeat_index",
                    "feature_path",
                    "synthetic"
                ]
            ]
        ],
        ignore_index=True
    )

    return (
        real_train,
        synthetic_train,
        combined
    )


# ============================================================
# BALANCED SAMPLER
# ============================================================

def create_balanced_sampler(
    manifest
):

    labels = []

    for target in (
        manifest[
            "target"
        ]
        .astype(str)
    ):

        if target == "Normal":

            labels.append(
                0
            )

        elif target == "Fibrosis":

            labels.append(
                1
            )

        else:

            raise ValueError(
                f"Unknown target: {target}"
            )

    labels = np.asarray(
        labels
    )

    counts = np.bincount(
        labels,
        minlength=2
    )

    print(
        "\nCNN pretraining class counts:"
    )

    print(
        "Normal   :",
        counts[0]
    )

    print(
        "Fibrosis :",
        counts[1]
    )

    weights = np.zeros(
        len(labels),
        dtype=np.float64
    )

    for class_id in [
        0,
        1
    ]:

        if counts[class_id] > 0:

            weights[
                labels == class_id
            ] = (
                1.0
                / counts[class_id]
            )

    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(
            weights
        ).double(),
        num_samples=len(
            labels
        ),
        replacement=True
    )

    return sampler


# ============================================================
# PRETRAIN CNN
# ============================================================

def pretrain_cnn(
    fold,
    combined_manifest
):

    print("\n")
    print("=" * 80)
    print(
        f"FOLD {fold} - CNN PRETRAINING"
    )
    print("=" * 80)

    dataset = CNNFeatureDataset(
        combined_manifest
    )

    sampler = create_balanced_sampler(
        combined_manifest
    )

    loader = DataLoader(
        dataset,
        batch_size=CNN_BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS
    )

    model = CNNClassifier().to(
        DEVICE
    )

    # --------------------------------------------------------
    # Class weights are intentionally NOT applied here
    # because the sampler already balances the classes.
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CNN_LR,
        weight_decay=CNN_WEIGHT_DECAY
    )

    best_loss = np.inf

    best_epoch = 0

    patience = 0

    model_path = (
        MODEL_ROOT
        / f"fold_{fold}"
        / "synthetic_pretrained_cnn.pth"
    )

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    history = []

    for epoch in range(
        1,
        CNN_EPOCHS + 1
    ):

        model.train()

        total_loss = 0.0

        correct = 0

        total = 0

        for (
            x,
            y
        ) in loader:

            x = x.to(
                DEVICE
            )

            y = y.to(
                DEVICE
            )

            optimizer.zero_grad()

            logits = model(
                x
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

            correct += (
                predictions == y
            ).sum().item()

            total += x.size(0)

        average_loss = (
            total_loss
            / total
        )

        accuracy = (
            correct
            / total
        )

        history.append(
            {
                "epoch":
                    epoch,

                "loss":
                    average_loss,

                "accuracy":
                    accuracy
            }
        )

        print(
            f"Epoch "
            f"{epoch:03d}/{CNN_EPOCHS} | "
            f"Loss "
            f"{average_loss:.4f} | "
            f"Accuracy "
            f"{accuracy:.4f}"
        )

        if average_loss < best_loss:

            best_loss = average_loss

            best_epoch = epoch

            patience = 0

            torch.save(
                {
                    "fold":
                        fold,

                    "epoch":
                        epoch,

                    "model_state_dict":
                        model.state_dict(),

                    "best_loss":
                        best_loss
                },
                model_path
            )

            print(
                "    BEST CNN ENCODER SAVED"
            )

        else:

            patience += 1

            if patience >= CNN_PATIENCE:

                print(
                    "    CNN pretraining early stopped."
                )

                break

    pd.DataFrame(
        history
    ).to_csv(
        MODEL_ROOT
        / f"fold_{fold}"
        / "cnn_pretraining_history.csv",
        index=False
    )

    print(
        "\nBest CNN epoch:",
        best_epoch
    )

    print(
        "Best CNN loss:",
        f"{best_loss:.6f}"
    )

    print(
        "Saved:",
        model_path
    )

    return model_path


# ============================================================
# BUILD REAL RECORDING SEQUENCES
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
            group[
                "target"
            ]
            .astype(str)
            .unique()
        )

        if len(labels) != 1:

            raise ValueError(
                f"Mixed target in recording "
                f"{recording_id}"
            )

        target = labels[0]

        if target == "Normal":

            label = 0

        elif target == "Fibrosis":

            label = 1

        else:

            raise ValueError(
                f"Unknown target: {target}"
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

                "num_lungbeats":
                    len(group)
            }
        )

    return pd.DataFrame(
        records
    )


# ============================================================
# REAL RECORDING DATASET
# ============================================================

class RecordingDataset(
    Dataset
):

    def __init__(
        self,
        dataframe
    ):

        self.df = (
            dataframe
            .reset_index(drop=True)
        )

    def __len__(
        self
    ):

        return len(
            self.df
        )

    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[
            index
        ]

        sequence = []

        for path in (
            row[
                "feature_paths"
            ]
        ):

            sequence.append(
                load_feature(
                    path
                )
            )

        sequence = np.stack(
            sequence,
            axis=0
        )

        return (
            torch.from_numpy(
                sequence
            ),
            torch.tensor(
                int(
                    row[
                        "label"
                    ]
                ),
                dtype=torch.long
            ),
            str(
                row[
                    "subject_id"
                ]
            ),
            str(
                row[
                    "recording_id"
                ]
            )
        )


# ============================================================
# COLLATE VARIABLE-LENGTH RECORDINGS
# ============================================================

def recording_collate_fn(
    batch
):

    sequences = []

    labels = []

    subjects = []

    recordings = []

    lengths = []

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
    # Sort descending for packed sequence
    # --------------------------------------------------------

    order = sorted(
        range(
            len(lengths)
        ),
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

    max_length = max(
        lengths
    )

    padded = torch.zeros(
        (
            len(sequences),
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

    labels = torch.stack(
        labels
    )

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
# TRANSFER CNN-BiLSTM
# ============================================================

class TransferCNNBiLSTM(
    nn.Module
):

    def __init__(
        self,
        pretrained_encoder
    ):

        super().__init__()

        self.encoder = pretrained_encoder

        self.lstm = nn.LSTM(
            input_size=CNN_FEATURES,
            hidden_size=LSTM_HIDDEN,
            num_layers=LSTM_LAYERS,
            batch_first=True,
            bidirectional=True
        )

        self.classifier = nn.Sequential(

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                LSTM_HIDDEN * 2,
                64
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Dropout(
                0.25
            ),

            nn.Linear(
                64,
                NUM_CLASSES
            )
        )

    def forward(
        self,
        x,
        lengths
    ):

        batch_size = x.size(
            0
        )

        sequence_length = x.size(
            1
        )

        # ----------------------------------------------------
        # CNN encoding
        # ----------------------------------------------------

        x = x.reshape(
            batch_size * sequence_length,
            1,
            N_MELS,
            TIME_BINS
        )

        features = self.encoder(
            x
        )

        features = features.reshape(
            batch_size,
            sequence_length,
            CNN_FEATURES
        )

        # ----------------------------------------------------
        # Packed BiLSTM
        # ----------------------------------------------------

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

        output, _ = (
            nn.utils.rnn.pad_packed_sequence(
                packed_output,
                batch_first=True,
                total_length=sequence_length
            )
        )

        # ----------------------------------------------------
        # Masked mean pooling
        # ----------------------------------------------------

        indices = torch.arange(
            sequence_length,
            device=x.device
        )

        mask = (
            indices.unsqueeze(0)
            <
            lengths.to(
                x.device
            ).unsqueeze(1)
        )

        mask = mask.unsqueeze(
            -1
        ).float()

        output = (
            output
            * mask
        )

        pooled = (
            output.sum(
                dim=1
            )
            /
            lengths.to(
                x.device
            )
            .float()
            .unsqueeze(1)
        )

        return self.classifier(
            pooled
        )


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
        zero_division=0
    )

    metrics[
        "recall"
    ] = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    metrics[
        "f1"
    ] = f1_score(
        y_true,
        y_pred,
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
        np.unique(
            y_true
        )
    ) == 2:

        metrics[
            "roc_auc"
        ] = roc_auc_score(
            y_true,
            y_prob
        )

        metrics[
            "pr_auc"
        ] = average_precision_score(
            y_true,
            y_prob
        )

    else:

        metrics[
            "roc_auc"
        ] = np.nan

        metrics[
            "pr_auc"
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
        "specificity"
    ] = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0.0
    )

    metrics[
        "sensitivity"
    ] = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    metrics["tn"] = int(tn)
    metrics["fp"] = int(fp)
    metrics["fn"] = int(fn)
    metrics["tp"] = int(tp)

    return metrics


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

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        true_values = (
            y.cpu()
            .numpy()
        )

        predicted_values = (
            predictions.cpu()
            .numpy()
        )

        fibrosis_probability = (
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
            fibrosis_probability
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
                            fibrosis_probability[i]
                        ),

                    "sequence_length":
                        int(
                            lengths[i]
                            .item()
                        )
                }
            )

    metrics = calculate_metrics(
        np.asarray(
            y_true
        ),
        np.asarray(
            y_pred
        ),
        np.asarray(
            y_prob
        )
    )

    return (
        total_loss
        / len(
            loader.dataset
        ),
        metrics,
        pd.DataFrame(
            rows
        )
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
    )

    val_subjects = set(
        val_df[
            "subject_id"
        ]
    )

    test_subjects = set(
        test_df[
            "subject_id"
        ]
    )

    if train_subjects & val_subjects:

        raise RuntimeError(
            "TRAIN/VALIDATION subject leakage."
        )

    if train_subjects & test_subjects:

        raise RuntimeError(
            "TRAIN/TEST subject leakage."
        )

    if val_subjects & test_subjects:

        raise RuntimeError(
            "VALIDATION/TEST subject leakage."
        )

    print(
        "\nSubject-level leakage check: PASSED"
    )


# ============================================================
# TRAIN ONE LOSO FOLD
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

    # ========================================================
    # BUILD CNN PRETRAINING DATA
    # ========================================================

    (
        real_train,
        synthetic_train,
        combined_train
    ) = build_pretraining_manifest(
        fold
    )

    print(
        "\nCNN pretraining:"
    )

    print(
        "Real training features      :",
        len(real_train)
    )

    print(
        "Synthetic Fibrosis features :",
        len(synthetic_train)
    )

    print(
        "Combined features           :",
        len(combined_train)
    )

    # --------------------------------------------------------
    # Synthetic subject safety
    # --------------------------------------------------------

    synthetic_subjects = set(
        synthetic_train[
            "subject_id"
        ]
        .astype(str)
    )

    real_train_subjects = set(
        real_train[
            "subject_id"
        ]
        .astype(str)
    )

    if not synthetic_subjects.issubset(
        real_train_subjects
    ):

        raise RuntimeError(
            "Synthetic sample belongs to a "
            "subject not present in training."
        )

    # ========================================================
    # STAGE 1: CNN PRETRAINING
    # ========================================================

    pretrained_path = pretrain_cnn(
        fold,
        combined_train
    )

    checkpoint = torch.load(
        pretrained_path,
        map_location=DEVICE
    )

    pretrained_cnn = CNNClassifier()

    pretrained_cnn.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    pretrained_encoder = (
        pretrained_cnn.encoder
    )

    # ========================================================
    # REAL RECORDING SEQUENCES
    # ========================================================

    train_recording_df = build_recordings(
        real_train
    )

    val_manifest = load_manifest(
        fold,
        "validation"
    )

    test_manifest = load_manifest(
        fold,
        "test"
    )

    val_recording_df = build_recordings(
        val_manifest
    )

    test_recording_df = build_recordings(
        test_manifest
    )

    verify_subject_separation(
        train_recording_df,
        val_recording_df,
        test_recording_df
    )

    print(
        "\nRecording counts:"
    )

    print(
        "Train      :",
        len(
            train_recording_df
        )
    )

    print(
        "Validation :",
        len(
            val_recording_df
        )
    )

    print(
        "Test       :",
        len(
            test_recording_df
        )
    )

    # ========================================================
    # DATASETS
    # ========================================================

    train_dataset = RecordingDataset(
        train_recording_df
    )

    val_dataset = RecordingDataset(
        val_recording_df
    )

    test_dataset = RecordingDataset(
        test_recording_df
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=LSTM_BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=recording_collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=LSTM_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=recording_collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=LSTM_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=recording_collate_fn
    )

    # ========================================================
    # MODEL
    # ========================================================

    model = TransferCNNBiLSTM(
        pretrained_encoder
    ).to(
        DEVICE
    )

    # --------------------------------------------------------
    # Recording-level class weighting
    # --------------------------------------------------------

    counts = (
        train_recording_df[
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

    class_weights = torch.tensor(
        [
            weight_normal,
            weight_fibrosis
        ],
        dtype=torch.float32,
        device=DEVICE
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
        lr=LSTM_LR,
        weight_decay=LSTM_WEIGHT_DECAY
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=3
        )
    )

    # ========================================================
    # OUTPUT DIRECTORIES
    # ========================================================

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

    best_path = (
        fold_model_dir
        / "best_synthetic_transfer_cnn_bilstm.pth"
    )

    # ========================================================
    # TRAINING
    # ========================================================

    best_val_ba = -np.inf

    best_epoch = 0

    patience = 0

    history = []

    for epoch in range(
        1,
        LSTM_EPOCHS + 1
    ):

        model.train()

        total_loss = 0.0

        y_true = []

        y_pred = []

        for batch in train_loader:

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

            predictions = torch.argmax(
                logits,
                dim=1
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

        train_loss = (
            total_loss
            / len(
                train_loader.dataset
            )
        )

        train_ba = balanced_accuracy_score(
            y_true,
            y_pred
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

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

        lr = (
            optimizer
            .param_groups[0]["lr"]
        )

        history.append(
            {
                "epoch":
                    epoch,

                "train_loss":
                    train_loss,

                "train_balanced_accuracy":
                    train_ba,

                "val_loss":
                    val_loss,

                "val_accuracy":
                    val_metrics[
                        "accuracy"
                    ],

                "val_balanced_accuracy":
                    val_ba,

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

                "val_pr_auc":
                    val_metrics[
                        "pr_auc"
                    ],

                "learning_rate":
                    lr
            }
        )

        print(
            f"Epoch "
            f"{epoch:03d}/{LSTM_EPOCHS} | "
            f"Train Loss "
            f"{train_loss:.4f} | "
            f"Train BA "
            f"{train_ba:.4f} | "
            f"Val Loss "
            f"{val_loss:.4f} | "
            f"Val BA "
            f"{val_ba:.4f} | "
            f"Val F1 "
            f"{val_metrics['f1']:.4f}"
        )

        # ----------------------------------------------------
        # Best validation model
        # ----------------------------------------------------

        if val_ba > best_val_ba:

            best_val_ba = val_ba

            best_epoch = epoch

            patience = 0

            torch.save(
                {
                    "fold":
                        fold,

                    "epoch":
                        epoch,

                    "model_state_dict":
                        model.state_dict(),

                    "best_val_balanced_accuracy":
                        best_val_ba,

                    "pretrained_cnn":
                        str(
                            pretrained_path
                        )
                },
                best_path
            )

            print(
                "    BEST MODEL SAVED"
            )

        else:

            patience += 1

            if patience >= LSTM_PATIENCE:

                print(
                    "    Early stopping."
                )

                break

    # ========================================================
    # SAVE HISTORY
    # ========================================================

    pd.DataFrame(
        history
    ).to_csv(
        fold_result_dir
        / "training_history.csv",
        index=False
    )

    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

    checkpoint = torch.load(
        best_path,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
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

    test_predictions.to_csv(
        fold_result_dir
        / "test_recording_predictions.csv",
        index=False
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

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        fold_result_dir
        / "confusion_matrix.csv"
    )

    # ========================================================
    # RESULT
    # ========================================================

    result = {

        "model":
            "CNN-BiLSTM-Synthetic-Transfer",

        "fold":
            fold,

        "best_epoch":
            best_epoch,

        "best_validation_balanced_accuracy":
            best_val_ba,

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

        "test_pr_auc":
            test_metrics[
                "pr_auc"
            ],

        "test_specificity":
            test_metrics[
                "specificity"
            ],

        "test_sensitivity":
            test_metrics[
                "sensitivity"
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
            ]
    }

    pd.DataFrame(
        [result]
    ).to_csv(
        fold_result_dir
        / "test_metrics.csv",
        index=False
    )

    print("\n")
    print("-" * 80)
    print(
        f"FOLD {fold} FINAL TEST"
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
        "Test Accuracy       :",
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        "Test Balanced Acc.  :",
        f"{test_metrics['balanced_accuracy']:.4f}"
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
        "Test ROC-AUC        :",
        f"{test_metrics['roc_auc']:.4f}"
    )

    print(
        "Test PR-AUC         :",
        f"{test_metrics['pr_auc']:.4f}"
    )

    print(
        "Sensitivity         :",
        f"{test_metrics['sensitivity']:.4f}"
    )

    print(
        "Specificity         :",
        f"{test_metrics['specificity']:.4f}"
    )

    print(
        "\nConfusion matrix:"
    )

    print(
        pd.DataFrame(
            cm,
            index=CLASS_NAMES,
            columns=CLASS_NAMES
        )
    )

    return result


# ============================================================
# RUN ALL FOLDS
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
# CROSS-FOLD SUMMARY
# ============================================================

results_df = pd.DataFrame(
    all_results
)

results_path = (
    RESULT_ROOT
    / "restrictive_cnn_bilstm_synthetic_loso_metrics.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

metric_columns = [
    "test_accuracy",
    "test_balanced_accuracy",
    "test_precision",
    "test_recall",
    "test_f1",
    "test_mcc",
    "test_cohen_kappa",
    "test_roc_auc",
    "test_pr_auc",
    "test_specificity",
    "test_sensitivity"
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
    / "restrictive_cnn_bilstm_synthetic_loso_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 80)
print("SYNTHETIC-TRANSFER CNN-BiLSTM COMPLETED")
print("=" * 80)

print(
    "\nFold results:"
)

print(
    results_df[
        [
            "fold",
            "test_accuracy",
            "test_balanced_accuracy",
            "test_f1",
            "test_mcc",
            "test_roc_auc",
            "test_pr_auc",
            "test_sensitivity",
            "test_specificity"
        ]
    ]
    .to_string(
        index=False
    )
)

print(
    "\nCross-fold summary:"
)

print(
    summary_df.to_string(
        index=False
    )
)

print(
    "\nResults:"
)

print(
    results_path
)

print(
    "\nSummary:"
)

print(
    summary_path
)

print("\n")
print("=" * 80)
print("EXPERIMENTAL SAFETY")
print("=" * 80)

print(
    "Synthetic Fibrosis features were used "
    "only during fold-specific CNN pretraining."
)

print(
    "BiLSTM sequences contain only real recordings."
)

print(
    "Validation and test data were never used "
    "for synthetic generation or CNN pretraining."
)

print(
    "Synthetic samples do not represent new subjects."
)

print(
    "The independent Fibrosis cohort remains "
    "four subjects."
)

print(
    "\nDo NOT tune the model using test results."
)