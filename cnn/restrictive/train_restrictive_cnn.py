from pathlib import Path
import random
import json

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
    / "CNN"
)

RESULT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "Restrictive"
    / "CNN"
)

MODEL_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

# ------------------------------------------------------------
# Training
# ------------------------------------------------------------

SEED = 42

EPOCHS = 50

BATCH_SIZE = 32

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-4

PATIENCE = 10

NUM_WORKERS = 0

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
print("CNN BASELINE TRAINING")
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
print("Epochs       :", EPOCHS)
print("Batch size   :", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Weight decay :", WEIGHT_DECAY)
print("Patience     :", PATIENCE)


# ============================================================
# DATASET
# ============================================================

class RestrictiveLogMelDataset(
    Dataset
):

    def __init__(
        self,
        manifest
    ):

        self.manifest = (
            manifest
            .reset_index(drop=True)
        )

    def __len__(self):

        return len(self.manifest)

    def __getitem__(
        self,
        index
    ):

        row = self.manifest.iloc[
            index
        ]

        feature_path = Path(
            row["feature_path"]
        )

        feature = np.load(
            feature_path
        ).astype(
            np.float32
        )

        # ----------------------------------------------------
        # Expected shape:
        # [64, 126]
        # ----------------------------------------------------

        if feature.ndim != 2:

            raise ValueError(
                f"Expected 2D feature, "
                f"got {feature.shape}:\n"
                f"{feature_path}"
            )

        if feature.shape != (
            64,
            126
        ):

            raise ValueError(
                f"Unexpected feature shape "
                f"{feature.shape}:\n"
                f"{feature_path}"
            )

        # ----------------------------------------------------
        # Add channel dimension
        # [1, 64, 126]
        # ----------------------------------------------------

        feature = torch.from_numpy(
            feature
        ).unsqueeze(0)

        # ----------------------------------------------------
        # Label
        # ----------------------------------------------------

        target = (
            0
            if str(row["target"])
            == "Normal"
            else 1
        )

        return (
            feature,
            torch.tensor(
                target,
                dtype=torch.long
            ),
            str(row["subject_id"]),
            str(row["recording_id"]),
            int(row["lungbeat_index"])
        )


# ============================================================
# CNN MODEL
# ============================================================

class RestrictiveCNN(
    nn.Module
):

    def __init__(
        self
    ):

        super().__init__()

        self.features = nn.Sequential(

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
            ),

            nn.Conv2d(
                128,
                256,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(
                256
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(
                0.4
            ),

            nn.Linear(
                256,
                128
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Dropout(
                0.3
            ),

            nn.Linear(
                128,
                NUM_CLASSES
            )
        )

    def forward(
        self,
        x
    ):

        x = self.features(
            x
        )

        x = self.classifier(
            x
        )

        return x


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
        x
        for x in required
        if x not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns in {path}: "
            f"{missing}"
        )

    return df


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(
    train_df
):

    counts = (
        train_df[
            "target"
        ]
        .value_counts()
    )

    normal_count = int(
        counts.get(
            "Normal",
            0
        )
    )

    fibrosis_count = int(
        counts.get(
            "Fibrosis",
            0
        )
    )

    if (
        normal_count == 0
        or fibrosis_count == 0
    ):

        raise ValueError(
            "Training split must contain "
            "both classes."
        )

    total = (
        normal_count
        + fibrosis_count
    )

    weight_normal = (
        total
        / (
            2
            * normal_count
        )
    )

    weight_fibrosis = (
        total
        / (
            2
            * fibrosis_count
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

    return (
        weights,
        normal_count,
        fibrosis_count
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

    metrics["accuracy"] = (
        accuracy_score(
            y_true,
            y_pred
        )
    )

    metrics["balanced_accuracy"] = (
        balanced_accuracy_score(
            y_true,
            y_pred
        )
    )

    metrics["precision"] = (
        precision_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0
        )
    )

    metrics["recall"] = (
        recall_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0
        )
    )

    metrics["f1"] = (
        f1_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0
        )
    )

    metrics["mcc"] = (
        matthews_corrcoef(
            y_true,
            y_pred
        )
    )

    metrics["cohen_kappa"] = (
        cohen_kappa_score(
            y_true,
            y_pred
        )
    )

    if len(
        np.unique(y_true)
    ) == 2:

        metrics["roc_auc"] = (
            roc_auc_score(
                y_true,
                y_prob
            )
        )

    else:

        metrics["roc_auc"] = np.nan

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = (
        cm.ravel()
    )

    metrics["normal_specificity"] = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    metrics["fibrosis_sensitivity"] = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    metrics["tn"] = int(tn)
    metrics["fp"] = int(fp)
    metrics["fn"] = int(fn)
    metrics["tp"] = int(tp)

    return metrics


# ============================================================
# RUN ONE EPOCH
# ============================================================

def run_train_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0

    all_true = []
    all_pred = []

    for batch in loader:

        x, y, _, _, _ = batch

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

        all_true.extend(
            y.detach()
            .cpu()
            .numpy()
        )

        all_pred.extend(
            predictions.detach()
            .cpu()
            .numpy()
        )

    average_loss = (
        total_loss
        / len(loader.dataset)
    )

    metrics = calculate_metrics(
        np.asarray(all_true),
        np.asarray(all_pred),
        np.asarray(all_pred)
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

    all_true = []
    all_pred = []
    all_prob = []

    metadata = []

    for batch in loader:

        (
            x,
            y,
            subjects,
            recordings,
            indices
        ) = batch

        x = x.to(
            DEVICE
        )

        y = y.to(
            DEVICE
        )

        logits = model(
            x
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

        all_true.extend(
            y.cpu()
            .numpy()
        )

        all_pred.extend(
            predictions.cpu()
            .numpy()
        )

        all_prob.extend(
            probabilities[
                :,
                1
            ]
            .cpu()
            .numpy()
        )

        for i in range(
            len(subjects)
        ):

            metadata.append(
                {
                    "subject_id":
                        subjects[i],

                    "recording_id":
                        recordings[i],

                    "lungbeat_index":
                        int(
                            indices[i]
                        )
                }
            )

    average_loss = (
        total_loss
        / len(loader.dataset)
    )

    y_true = np.asarray(
        all_true
    )

    y_pred = np.asarray(
        all_pred
    )

    y_prob = np.asarray(
        all_prob
    )

    metrics = calculate_metrics(
        y_true,
        y_pred,
        y_prob
    )

    predictions_df = pd.DataFrame(
        metadata
    )

    predictions_df[
        "true_label"
    ] = y_true

    predictions_df[
        "predicted_label"
    ] = y_pred

    predictions_df[
        "prob_fibrosis"
    ] = y_prob

    return (
        average_loss,
        metrics,
        predictions_df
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

    train_df = load_manifest(
        fold,
        "train"
    )

    val_df = load_manifest(
        fold,
        "validation"
    )

    test_df = load_manifest(
        fold,
        "test"
    )

    print("\nLungBeat counts:")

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

    print("\nTrain distribution:")

    print(
        train_df[
            "target"
        ]
        .value_counts()
        .to_string()
    )

    print("\nValidation distribution:")

    print(
        val_df[
            "target"
        ]
        .value_counts()
        .to_string()
    )

    print("\nTest distribution:")

    print(
        test_df[
            "target"
        ]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------------
    # Class weights
    # --------------------------------------------------------

    (
        class_weights,
        normal_count,
        fibrosis_count
    ) = calculate_class_weights(
        train_df
    )

    print("\nClass weights:")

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

    # --------------------------------------------------------
    # Datasets
    # --------------------------------------------------------

    train_dataset = (
        RestrictiveLogMelDataset(
            train_df
        )
    )

    val_dataset = (
        RestrictiveLogMelDataset(
            val_df
        )
    )

    test_dataset = (
        RestrictiveLogMelDataset(
            test_df
        )
    )

    # --------------------------------------------------------
    # Loaders
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = (
        RestrictiveCNN()
        .to(DEVICE)
    )

    print("\nModel:")

    print(
        model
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
    # Fold output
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
        / "best_restrictive_cnn.pth"
    )

    history = []

    best_val_balanced_accuracy = -np.inf

    best_epoch = 0

    patience_counter = 0

    # ========================================================
    # TRAINING
    # ========================================================

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        train_loss, train_metrics = (
            run_train_epoch(
                model,
                train_loader,
                criterion,
                optimizer
            )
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

        current_val_score = (
            val_metrics[
                "balanced_accuracy"
            ]
        )

        scheduler.step(
            current_val_score
        )

        learning_rate = (
            optimizer.param_groups[
                0
            ]["lr"]
        )

        history.append(
            {
                "epoch": epoch,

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
            f"{val_metrics['balanced_accuracy']:.4f} | "
            f"Val F1 "
            f"{val_metrics['f1']:.4f}"
        )

        # ----------------------------------------------------
        # Best validation model
        # ----------------------------------------------------

        if (
            current_val_score
            > best_val_balanced_accuracy
        ):

            best_val_balanced_accuracy = (
                current_val_score
            )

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
                        best_val_balanced_accuracy,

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
    # SAVE HISTORY
    # ========================================================

    history_df = pd.DataFrame(
        history
    )

    history_path = (
        fold_result_dir
        / "training_history.csv"
    )

    history_df.to_csv(
        history_path,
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

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    final_val_predictions.to_csv(
        fold_result_dir
        / "validation_predictions.csv",
        index=False
    )

    test_predictions.to_csv(
        fold_result_dir
        / "test_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics_row = {

        "model":
            "CNN",

        "fold":
            fold,

        "best_epoch":
            best_epoch,

        "best_validation_balanced_accuracy":
            best_val_balanced_accuracy,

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
            test_metrics["tn"],

        "test_fp":
            test_metrics["fp"],

        "test_fn":
            test_metrics["fn"],

        "test_tp":
            test_metrics["tp"],

        "test_loss":
            test_loss
    }

    metrics_df = pd.DataFrame(
        [metrics_row]
    )

    metrics_df.to_csv(
        fold_result_dir
        / "test_metrics.csv",
        index=False
    )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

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
    ) as f:

        f.write(
            report
        )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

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
    # PRINT RESULT
    # ========================================================

    print("\n")
    print("-" * 80)
    print(
        f"FOLD {fold} FINAL TEST RESULT"
    )
    print("-" * 80)

    print(
        "Best epoch          :",
        best_epoch
    )

    print(
        "Validation BA       :",
        f"{best_val_balanced_accuracy:.4f}"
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
        "Fibrosis Sensitivity:",
        f"{test_metrics['fibrosis_sensitivity']:.4f}"
    )

    return metrics_row


# ============================================================
# RUN ALL FOLDS
# ============================================================

all_fold_metrics = []

for fold in range(
    1,
    5
):

    result = train_fold(
        fold
    )

    all_fold_metrics.append(
        result
    )


# ============================================================
# CROSS-FOLD RESULTS
# ============================================================

results_df = pd.DataFrame(
    all_fold_metrics
)

results_path = (
    RESULT_ROOT
    / "restrictive_cnn_loso_metrics.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

# ============================================================
# SUMMARY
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
    / "restrictive_cnn_loso_summary.csv"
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
print("RESTRICTIVE CNN LOSO COMPLETED")
print("=" * 80)

print("\nFold metrics:")
print(
    results_df[
        [
            "fold",
            "test_accuracy",
            "test_balanced_accuracy",
            "test_f1",
            "test_mcc",
            "test_roc_auc",
            "test_fibrosis_sensitivity"
        ]
    ].to_string(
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

print("\nIMPORTANT:")
print(
    "This is the REAL-DATA CNN baseline."
)

print(
    "No synthetic data was used."
)

print(
    "Test data was not used for model selection."
)

print(
    "Do NOT tune the CNN based on the test results."
)