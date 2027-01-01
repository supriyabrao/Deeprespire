from pathlib import Path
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

MODEL_ROOT = (
    PROJECT_ROOT
    / "models"
    / "restrictive"
    / "CNN_BiLSTM_SYNTHETIC"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "Restrictive"
    / "CNN_BiLSTM_SYNTHETIC"
    / "threshold_analysis"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# MODEL CONFIGURATION
# MUST MATCH THE TRAINING SCRIPT
# ============================================================

N_MELS = 64
TIME_BINS = 126

CNN_FEATURES = 128

LSTM_HIDDEN = 64

LSTM_LAYERS = 1

NUM_CLASSES = 2

DROPOUT = 0.35

BATCH_SIZE = 4

NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# THRESHOLDS
# ============================================================

THRESHOLDS = np.round(
    np.arange(
        0.10,
        0.51,
        0.01
    ),
    2
)


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("RESTRICTIVE LUNG FIBROSIS")
print("VALIDATION-ONLY THRESHOLD CALIBRATION")
print("=" * 80)

print(
    "\nDevice:",
    DEVICE
)

print(
    "\nFeature root:"
)

print(
    FEATURE_ROOT
)

print(
    "\nModel root:"
)

print(
    MODEL_ROOT
)

print(
    "\nOutput root:"
)

print(
    OUTPUT_ROOT
)

print(
    "\nIMPORTANT:"
)

print(
    "Validation data is used to select the threshold."
)

print(
    "Test data is used ONLY after the threshold is frozen."
)

print(
    "No model retraining is performed."
)


# ============================================================
# FEATURE PATH RESOLUTION
# ============================================================

def resolve_feature_path(
    path
):

    path = Path(
        str(path)
    )

    # Direct path
    if path.is_absolute() and path.exists():

        return path

    # Relative to project
    candidate = (
        PROJECT_ROOT
        / path
    )

    if candidate.exists():

        return candidate

    # Relative to feature root
    candidate = (
        FEATURE_ROOT
        / path
    )

    if candidate.exists():

        return candidate

    # Filename search
    matches = list(
        FEATURE_ROOT.rglob(
            path.name
        )
    )

    if len(matches) == 1:

        return matches[0]

    if len(matches) > 1:

        # Prefer exact suffix/path match if possible
        for match in matches:

            if str(match).endswith(
                str(path)
            ):

                return match

        return matches[0]

    raise FileNotFoundError(
        f"Feature file not found:\n{path}"
    )


# ============================================================
# LOAD FEATURE
# ============================================================

def load_feature(
    path
):

    resolved = resolve_feature_path(
        path
    )

    feature = np.load(
        resolved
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
            f"\nFile:"
            f"\n{resolved}"
        )

    feature = np.nan_to_num(
        feature,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return feature


# ============================================================
# LOAD MANIFEST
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
            f"\nManifest not found:\n{path}"
        )

    df = pd.read_csv(
        path
    )

    required_columns = [
        "subject_id",
        "recording_id",
        "target",
        "lungbeat_index",
        "feature_path"
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"\nMissing columns in {path}:"
            f"\n{missing}"
        )

    return df


# ============================================================
# CONVERT TARGET
# ============================================================

def target_to_label(
    target
):

    target = str(
        target
    ).strip()

    if target == "Normal":

        return 0

    if target == "Fibrosis":

        return 1

    raise ValueError(
        f"Unknown target: {target}"
    )


# ============================================================
# BUILD REAL RECORDINGS
# ============================================================

def build_recordings(
    manifest
):

    recordings = []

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

        targets = (
            group[
                "target"
            ]
            .astype(str)
            .unique()
        )

        if len(targets) != 1:

            raise ValueError(
                f"Recording contains multiple "
                f"targets: {recording_id}"
            )

        target = targets[0]

        label = target_to_label(
            target
        )

        recordings.append(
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
        recordings
    )


# ============================================================
# RECORDING DATASET
# ============================================================

class RecordingDataset(
    Dataset
):

    def __init__(
        self,
        recordings
    ):

        self.df = (
            recordings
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

        features = []

        for feature_path in (
            row[
                "feature_paths"
            ]
        ):

            features.append(
                load_feature(
                    feature_path
                )
            )

        sequence = np.stack(
            features,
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
# VARIABLE-LENGTH COLLATE
# ============================================================

def recording_collate_fn(
    batch
):

    sequences = []

    labels = []

    subjects = []

    recording_ids = []

    lengths = []

    for (
        sequence,
        label,
        subject,
        recording_id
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

        recording_ids.append(
            recording_id
        )

        lengths.append(
            sequence.shape[0]
        )

    # --------------------------------------------------------
    # Sort by sequence length descending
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

    recording_ids = [
        recording_ids[i]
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
        recording_ids
    )


# ============================================================
# CNN ENCODER
# EXACTLY MATCHES TRAINING CODE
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
                (
                    1,
                    1
                )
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
# TRANSFER CNN-BILSTM
# EXACTLY MATCHES TRAINING CODE
# ============================================================

class TransferCNNBiLSTM(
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
        # CNN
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
            device=output.device
        )

        mask = (
            indices.unsqueeze(0)
            <
            lengths.to(
                output.device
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
                output.device
            )
            .float()
            .unsqueeze(1)
        )

        return self.classifier(
            pooled
        )


# ============================================================
# LOAD SAVED MODEL
# ============================================================

def load_model(
    fold
):

    model_path = (
        MODEL_ROOT
        / f"fold_{fold}"
        / "best_synthetic_transfer_cnn_bilstm.pth"
    )

    if not model_path.exists():

        raise FileNotFoundError(
            f"\nSaved model not found:\n{model_path}"
        )

    model = TransferCNNBiLSTM().to(
        DEVICE
    )

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    print(
        "\nLoaded model:"
    )

    print(
        model_path
    )

    if "epoch" in checkpoint:

        print(
            "Saved epoch:",
            checkpoint["epoch"]
        )

    if "best_val_balanced_accuracy" in checkpoint:

        print(
            "Saved validation BA:",
            checkpoint[
                "best_val_balanced_accuracy"
            ]
        )

    return model


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

@torch.no_grad()
def generate_predictions(
    model,
    recordings,
    split,
    fold
):

    dataset = RecordingDataset(
        recordings
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=recording_collate_fn
    )

    rows = []

    model.eval()

    for batch in loader:

        (
            x,
            y,
            lengths,
            subjects,
            recording_ids
        ) = batch

        x = x.to(
            DEVICE
        )

        lengths = lengths.to(
            DEVICE
        )

        logits = model(
            x,
            lengths
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        fibrosis_probability = (
            probabilities[
                :,
                1
            ]
            .cpu()
            .numpy()
        )

        y_true = (
            y.cpu()
            .numpy()
        )

        for i in range(
            len(subjects)
        ):

            rows.append(
                {
                    "fold":
                        fold,

                    "split":
                        split,

                    "subject_id":
                        subjects[i],

                    "recording_id":
                        recording_ids[i],

                    "true_label":
                        int(
                            y_true[i]
                        ),

                    "target":
                        (
                            "Fibrosis"
                            if int(
                                y_true[i]
                            ) == 1
                            else
                            "Normal"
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

    return pd.DataFrame(
        rows
    )


# ============================================================
# THRESHOLD METRICS
# ============================================================

def threshold_metrics(
    y_true,
    y_prob,
    threshold
):

    y_pred = (
        y_prob >= threshold
    ).astype(
        int
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[
            0,
            1
        ]
    )

    tn, fp, fn, tp = (
        cm.ravel()
    )

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "threshold":
            float(threshold),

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

        "sensitivity":
            sensitivity,

        "specificity":
            specificity,

        "precision":
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            ),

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

        "cohen_kappa":
            cohen_kappa_score(
                y_true,
                y_pred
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


# ============================================================
# SELECT THRESHOLD FROM VALIDATION
# ============================================================

def select_validation_threshold(
    validation_predictions
):

    y_true = (
        validation_predictions[
            "true_label"
        ]
        .astype(int)
        .to_numpy()
    )

    y_prob = (
        validation_predictions[
            "prob_fibrosis"
        ]
        .astype(float)
        .to_numpy()
    )

    # --------------------------------------------------------
    # Check that validation contains both classes
    # --------------------------------------------------------

    unique_classes = np.unique(
        y_true
    )

    if len(unique_classes) < 2:

        raise RuntimeError(
            "Validation set does not contain "
            "both classes. Cannot calibrate threshold."
        )

    rows = []

    for threshold in THRESHOLDS:

        result = threshold_metrics(
            y_true,
            y_prob,
            threshold
        )

        rows.append(
            result
        )

    curve = pd.DataFrame(
        rows
    )

    # --------------------------------------------------------
    # Primary criterion:
    # balanced accuracy
    #
    # Secondary:
    # F1
    #
    # Tertiary:
    # MCC
    #
    # --------------------------------------------------------

    ranked = (
        curve
        .sort_values(
            [
                "balanced_accuracy",
                "f1",
                "mcc"
            ],
            ascending=[
                False,
                False,
                False
            ]
        )
    )

    selected = ranked.iloc[
        0
    ]

    return (
        curve,
        selected
    )


# ============================================================
# TEST EVALUATION
# ============================================================

def evaluate_test(
    test_predictions,
    threshold
):

    y_true = (
        test_predictions[
            "true_label"
        ]
        .astype(int)
        .to_numpy()
    )

    y_prob = (
        test_predictions[
            "prob_fibrosis"
        ]
        .astype(float)
        .to_numpy()
    )

    metrics = threshold_metrics(
        y_true,
        y_prob,
        threshold
    )

    # --------------------------------------------------------
    # Threshold-independent metrics
    # --------------------------------------------------------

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

    return metrics


# ============================================================
# SUBJECT LEAKAGE CHECK
# ============================================================

def check_leakage(
    validation_recordings,
    test_recordings
):

    validation_subjects = set(
        validation_recordings[
            "subject_id"
        ]
        .astype(str)
    )

    test_subjects = set(
        test_recordings[
            "subject_id"
        ]
        .astype(str)
    )

    overlap = (
        validation_subjects
        &
        test_subjects
    )

    if overlap:

        raise RuntimeError(
            "Validation/test subject leakage detected:"
            f"\n{sorted(overlap)}"
        )

    print(
        "\nValidation/Test subject separation: PASSED"
    )


# ============================================================
# MAIN
# ============================================================

all_validation_predictions = []

all_test_predictions = []

all_threshold_curves = []

fold_threshold_results = []

fold_test_results = []


for fold in range(
    1,
    5
):

    print("\n")
    print("=" * 80)
    print(
        f"FOLD {fold}"
    )
    print("=" * 80)

    # ========================================================
    # LOAD MODEL
    # ========================================================

    model = load_model(
        fold
    )

    # ========================================================
    # LOAD REAL VALIDATION
    # ========================================================

    validation_manifest = load_manifest(
        fold,
        "validation"
    )

    test_manifest = load_manifest(
        fold,
        "test"
    )

    validation_recordings = build_recordings(
        validation_manifest
    )

    test_recordings = build_recordings(
        test_manifest
    )

    check_leakage(
        validation_recordings,
        test_recordings
    )

    print(
        "\nValidation recordings:",
        len(
            validation_recordings
        )
    )

    print(
        "Validation subjects:",
        sorted(
            validation_recordings[
                "subject_id"
            ]
            .unique()
        )
    )

    print(
        "\nTest recordings:",
        len(
            test_recordings
        )
    )

    print(
        "Test subjects:",
        sorted(
            test_recordings[
                "subject_id"
            ]
            .unique()
        )
    )

    print(
        "\nValidation target distribution:"
    )

    print(
        validation_recordings[
            "target"
        ]
        .value_counts()
        .to_string()
    )

    print(
        "\nTest target distribution:"
    )

    print(
        test_recordings[
            "target"
        ]
        .value_counts()
        .to_string()
    )

    # ========================================================
    # GENERATE VALIDATION PROBABILITIES
    # ========================================================

    print(
        "\nGenerating validation predictions..."
    )

    validation_predictions = generate_predictions(
        model,
        validation_recordings,
        "validation",
        fold
    )

    validation_predictions.to_csv(
        OUTPUT_ROOT
        / f"fold_{fold}_validation_predictions.csv",
        index=False
    )

    all_validation_predictions.append(
        validation_predictions
    )

    # ========================================================
    # GENERATE TEST PROBABILITIES
    # ========================================================

    print(
        "Generating test predictions..."
    )

    test_predictions = generate_predictions(
        model,
        test_recordings,
        "test",
        fold
    )

    test_predictions.to_csv(
        OUTPUT_ROOT
        / f"fold_{fold}_test_predictions.csv",
        index=False
    )

    all_test_predictions.append(
        test_predictions
    )

    # ========================================================
    # VALIDATION THRESHOLD SELECTION
    # ========================================================

    (
        threshold_curve,
        selected
    ) = select_validation_threshold(
        validation_predictions
    )

    threshold_curve[
        "fold"
    ] = fold

    all_threshold_curves.append(
        threshold_curve
    )

    selected_threshold = float(
        selected[
            "threshold"
        ]
    )

    fold_threshold_results.append(
        {
            "fold":
                fold,

            "selected_threshold":
                selected_threshold,

            "validation_balanced_accuracy":
                float(
                    selected[
                        "balanced_accuracy"
                    ]
                ),

            "validation_sensitivity":
                float(
                    selected[
                        "sensitivity"
                    ]
                ),

            "validation_specificity":
                float(
                    selected[
                        "specificity"
                    ]
                ),

            "validation_f1":
                float(
                    selected[
                        "f1"
                    ]
                ),

            "validation_mcc":
                float(
                    selected[
                        "mcc"
                    ]
                )
        }
    )

    # ========================================================
    # APPLY FROZEN THRESHOLD TO TEST
    # ========================================================

    test_metrics = evaluate_test(
        test_predictions,
        selected_threshold
    )

    test_metrics[
        "fold"
    ] = fold

    test_metrics[
        "selected_threshold"
    ] = selected_threshold

    fold_test_results.append(
        test_metrics
    )

    # ========================================================
    # PRINT FOLD RESULTS
    # ========================================================

    print("\n")
    print("-" * 80)
    print(
        f"FOLD {fold} THRESHOLD ANALYSIS"
    )
    print("-" * 80)

    print(
        "\nSelected threshold:",
        f"{selected_threshold:.2f}"
    )

    print(
        "\nValidation:"
    )

    print(
        f"Balanced Accuracy : "
        f"{selected['balanced_accuracy']:.4f}"
    )

    print(
        f"Sensitivity       : "
        f"{selected['sensitivity']:.4f}"
    )

    print(
        f"Specificity       : "
        f"{selected['specificity']:.4f}"
    )

    print(
        f"F1                : "
        f"{selected['f1']:.4f}"
    )

    print(
        f"MCC               : "
        f"{selected['mcc']:.4f}"
    )

    print(
        "\nTEST:"
    )

    print(
        f"Accuracy          : "
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy : "
        f"{test_metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Sensitivity       : "
        f"{test_metrics['sensitivity']:.4f}"
    )

    print(
        f"Specificity       : "
        f"{test_metrics['specificity']:.4f}"
    )

    print(
        f"Precision         : "
        f"{test_metrics['precision']:.4f}"
    )

    print(
        f"F1                : "
        f"{test_metrics['f1']:.4f}"
    )

    print(
        f"MCC               : "
        f"{test_metrics['mcc']:.4f}"
    )

    print(
        f"ROC-AUC           : "
        f"{test_metrics['roc_auc']:.4f}"
    )

    print(
        f"PR-AUC            : "
        f"{test_metrics['pr_auc']:.4f}"
    )

    print(
        "\nConfusion matrix:"
    )

    print(
        f"TN={test_metrics['tn']}  "
        f"FP={test_metrics['fp']}  "
        f"FN={test_metrics['fn']}  "
        f"TP={test_metrics['tp']}"
    )


# ============================================================
# COMBINE PREDICTIONS
# ============================================================

combined_validation_predictions = pd.concat(
    all_validation_predictions,
    ignore_index=True
)

combined_test_predictions = pd.concat(
    all_test_predictions,
    ignore_index=True
)

combined_threshold_curves = pd.concat(
    all_threshold_curves,
    ignore_index=True
)

threshold_results_df = pd.DataFrame(
    fold_threshold_results
)

test_results_df = pd.DataFrame(
    fold_test_results
)


# ============================================================
# SAVE
# ============================================================

combined_validation_predictions.to_csv(
    OUTPUT_ROOT
    / "all_validation_predictions.csv",
    index=False
)

combined_test_predictions.to_csv(
    OUTPUT_ROOT
    / "all_test_predictions.csv",
    index=False
)

combined_threshold_curves.to_csv(
    OUTPUT_ROOT
    / "all_validation_threshold_curves.csv",
    index=False
)

threshold_results_df.to_csv(
    OUTPUT_ROOT
    / "selected_thresholds_by_fold.csv",
    index=False
)

test_results_df.to_csv(
    OUTPUT_ROOT
    / "threshold_calibrated_test_results.csv",
    index=False
)


# ============================================================
# CROSS-FOLD SUMMARY
# ============================================================

metric_names = [
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "mcc",
    "cohen_kappa",
    "roc_auc",
    "pr_auc"
]

summary_rows = []

for metric in metric_names:

    values = (
        test_results_df[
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

summary_df.to_csv(
    OUTPUT_ROOT
    / "cross_fold_summary.csv",
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n")
print("=" * 80)
print("THRESHOLD ANALYSIS COMPLETED")
print("=" * 80)

print(
    "\nSelected thresholds:"
)

print(
    threshold_results_df.to_string(
        index=False
    )
)

print("\n")
print("=" * 80)
print("TEST RESULTS")
print("=" * 80)

print(
    test_results_df[
        [
            "fold",
            "selected_threshold",
            "accuracy",
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "precision",
            "f1",
            "mcc",
            "roc_auc",
            "pr_auc"
        ]
    ].to_string(
        index=False
    )
)

print("\n")
print("=" * 80)
print("CROSS-FOLD SUMMARY")
print("=" * 80)

print(
    summary_df.to_string(
        index=False
    )
)

print("\n")
print("=" * 80)
print("FILES SAVED")
print("=" * 80)

print(
    "\nOutput directory:"
)

print(
    OUTPUT_ROOT
)

print(
    "\nValidation predictions:"
)

print(
    OUTPUT_ROOT
    / "all_validation_predictions.csv"
)

print(
    "\nTest predictions:"
)

print(
    OUTPUT_ROOT
    / "all_test_predictions.csv"
)

print(
    "\nSelected thresholds:"
)

print(
    OUTPUT_ROOT
    / "selected_thresholds_by_fold.csv"
)

print(
    "\nThreshold curves:"
)

print(
    OUTPUT_ROOT
    / "all_validation_threshold_curves.csv"
)

print(
    "\nCross-fold summary:"
)

print(
    OUTPUT_ROOT
    / "cross_fold_summary.csv"
)

print("\n")
print("=" * 80)
print("METHODOLOGICAL CHECK")
print("=" * 80)

print(
    "Threshold selection: VALIDATION ONLY"
)

print(
    "Test data used for: FINAL EVALUATION ONLY"
)

print(
    "Model weights: NOT modified"
)

print(
    "Training: NOT repeated"
)

print(
    "Synthetic data: NOT used during threshold selection"
)

print(
    "Validation/test recordings: REAL ONLY"
)

print(
    "Subject-level separation: PRESERVED"
)

print("\nDONE.")