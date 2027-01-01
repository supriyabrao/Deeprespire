import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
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
    roc_curve
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = (
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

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
    "CNN_BiLSTM"
)

RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "results",
    "Restrictive",
    "BRACETS_ILD",
    "CNN_BiLSTM"
)

os.makedirs(
    RESULT_ROOT,
    exist_ok=True
)


# ============================================================
# CONFIG
# ============================================================

SEED = 42

BATCH_SIZE = 64

INPUT_HEIGHT = 64

INPUT_WIDTH = 126

NUM_CLASSES = 2

CNN_CHANNELS = 128

LSTM_HIDDEN = 128

LSTM_LAYERS = 2

LSTM_DROPOUT = 0.3

CLASS_TO_INDEX = {
    "Healthy": 0,
    "ILD": 1
}


torch.manual_seed(SEED)
np.random.seed(SEED)


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# DATASET
# ============================================================

class BRACETSLogMelDataset(Dataset):

    def __init__(
        self,
        dataframe
    ):

        self.df = (
            dataframe
            .reset_index(
                drop=True
            )
            .copy()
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

        row = (
            self.df.iloc[index]
        )

        feature = np.load(
            row["feature_path"]
        )

        if feature.shape != (
            INPUT_HEIGHT,
            INPUT_WIDTH
        ):

            raise ValueError(
                f"Unexpected shape "
                f"{feature.shape}: "
                f"{row['feature_path']}"
            )

        feature = (
            feature
            .astype(
                np.float32
            )
        )

        feature = np.expand_dims(
            feature,
            axis=0
        )

        return torch.tensor(
            feature,
            dtype=torch.float32
        )


# ============================================================
# SAME MODEL ARCHITECTURE
# ============================================================

class BRACETSCNNBiLSTM(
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
                CNN_CHANNELS,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(
                CNN_CHANNELS
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.MaxPool2d(
                2
            )
        )

        self.lstm_input_size = (
            CNN_CHANNELS * 8
        )

        self.bilstm = nn.LSTM(

            input_size=
                self.lstm_input_size,

            hidden_size=
                LSTM_HIDDEN,

            num_layers=
                LSTM_LAYERS,

            batch_first=True,

            bidirectional=True,

            dropout=
                LSTM_DROPOUT
                if LSTM_LAYERS > 1
                else 0.0
        )

        self.dropout = nn.Dropout(
            0.4
        )

        self.classifier = nn.Linear(
            LSTM_HIDDEN * 2,
            NUM_CLASSES
        )


    def forward(
        self,
        x
    ):

        x = self.cnn(
            x
        )

        batch_size = (
            x.size(0)
        )

        channels = (
            x.size(1)
        )

        mel_bins = (
            x.size(2)
        )

        time_steps = (
            x.size(3)
        )

        x = x.permute(
            0,
            3,
            1,
            2
        )

        x = x.contiguous().view(
            batch_size,
            time_steps,
            channels * mel_bins
        )

        x, _ = self.bilstm(
            x
        )

        x = torch.mean(
            x,
            dim=1
        )

        x = self.dropout(
            x
        )

        return self.classifier(
            x
        )


# ============================================================
# PREDICT LUNGBEAT PROBABILITIES
# ============================================================

def predict_probabilities(
    model,
    dataframe
):

    dataset = (
        BRACETSLogMelDataset(
            dataframe
        )
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model.eval()

    probabilities = []

    with torch.no_grad():

        for inputs in loader:

            inputs = inputs.to(
                DEVICE
            )

            outputs = model(
                inputs
            )

            probs = torch.softmax(
                outputs,
                dim=1
            )

            probabilities.extend(
                probs[:, 1]
                .cpu()
                .numpy()
                .tolist()
            )

    result = (
        dataframe
        .reset_index(
            drop=True
        )
        .copy()
    )

    result[
        "lungbeat_probability"
    ] = probabilities

    return result


# ============================================================
# SUBJECT AGGREGATION
# ============================================================

def aggregate_subjects(
    dataframe
):

    rows = []

    for subject_id, group in (
        dataframe
        .groupby(
            "subject_id"
        )
    ):

        rows.append(
            {
                "subject_id":
                    subject_id,

                "diagnosis":
                    group[
                        "diagnosis"
                    ].iloc[0],

                "true_label":
                    int(
                        group[
                            "label"
                        ].iloc[0]
                    ),

                "probability_ILD":
                    group[
                        "lungbeat_probability"
                    ].mean(),

                "lungbeat_count":
                    len(group)
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# FIND VALIDATION-OPTIMAL THRESHOLD
# ============================================================

def find_threshold(
    validation_subjects
):

    y_true = (
        validation_subjects[
            "true_label"
        ].values
    )

    y_prob = (
        validation_subjects[
            "probability_ILD"
        ].values
    )

    fpr, tpr, thresholds = (
        roc_curve(
            y_true,
            y_prob
        )
    )

    youden = (
        tpr - fpr
    )

    best_index = np.argmax(
        youden
    )

    threshold = thresholds[
        best_index
    ]

    # ROC thresholds can theoretically
    # produce inf/nan in edge cases.
    if not np.isfinite(
        threshold
    ):

        threshold = 0.5

    return float(
        threshold
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    dataframe,
    threshold
):

    y_true = (
        dataframe[
            "true_label"
        ].values
    )

    y_prob = (
        dataframe[
            "probability_ILD"
        ].values
    )

    y_pred = (
        y_prob >= threshold
    ).astype(
        int
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = (
        cm.ravel()
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0.0
    )

    return {

        "threshold":
            threshold,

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

        "sensitivity":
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
            roc_auc_score(
                y_true,
                y_prob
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
# MAIN
# ============================================================

def main():

    print()
    print("=" * 80)
    print("BRACETS ILD — VALIDATION THRESHOLD ANALYSIS")
    print("=" * 80)

    print(
        "\nDevice:",
        DEVICE
    )

    manifest = pd.read_csv(
        MANIFEST_PATH
    )

    folds = pd.read_csv(
        FOLDS_PATH
    )

    manifest[
        "subject_id"
    ] = (
        manifest[
            "subject_id"
        ]
        .astype(str)
        .str.zfill(2)
    )

    folds[
        "SubjectID"
    ] = (
        folds[
            "SubjectID"
        ]
        .astype(str)
        .str.zfill(2)
    )


    fold_results = []

    pooled_predictions = []


    # ========================================================
    # FIVE FOLDS
    # ========================================================

    for fold in range(
        1,
        6
    ):

        print()
        print("=" * 80)
        print(
            f"FOLD {fold}"
        )
        print("=" * 80)


        fold_column = (
            f"Fold{fold}"
        )


        official_train_subjects = (
            folds[
                folds[
                    fold_column
                ] == "Train"
            ][
                "SubjectID"
            ].tolist()
        )


        test_subjects = (
            folds[
                folds[
                    fold_column
                ] == "Test"
            ][
                "SubjectID"
            ].tolist()
        )


        training_pool = manifest[
            manifest[
                "subject_id"
            ].isin(
                official_train_subjects
            )
        ].copy()


        test_df = manifest[
            manifest[
                "subject_id"
            ].isin(
                test_subjects
            )
        ].copy()


        # ----------------------------------------------------
        # EXACT SAME SUBJECT-LEVEL VALIDATION SPLIT
        # ----------------------------------------------------

        subject_table = (
            training_pool[
                [
                    "subject_id",
                    "diagnosis",
                    "label"
                ]
            ]
            .drop_duplicates(
                "subject_id"
            )
        )


        train_sub, val_sub = (
            train_test_split(
                subject_table[
                    "subject_id"
                ].values,

                test_size=0.20,

                random_state=SEED,

                stratify=
                    subject_table[
                        "label"
                    ].values
            )
        )


        val_sub = set(
            val_sub
        )


        validation_df = training_pool[
            training_pool[
                "subject_id"
            ].isin(
                val_sub
            )
        ].copy()


        # ----------------------------------------------------
        # LOAD SAVED MODEL
        # ----------------------------------------------------

        model_path = os.path.join(
            MODEL_ROOT,
            f"fold_{fold}_best.pth"
        )


        if not os.path.exists(
            model_path
        ):

            raise FileNotFoundError(
                f"Model not found:\n"
                f"{model_path}"
            )


        model = (
            BRACETSCNNBiLSTM()
            .to(DEVICE)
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


        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        validation_lungbeat = (
            predict_probabilities(
                model,
                validation_df
            )
        )


        validation_subjects = (
            aggregate_subjects(
                validation_lungbeat
            )
        )


        threshold = (
            find_threshold(
                validation_subjects
            )
        )


        # ----------------------------------------------------
        # TEST
        # ----------------------------------------------------

        test_lungbeat = (
            predict_probabilities(
                model,
                test_df
            )
        )


        test_subjects_df = (
            aggregate_subjects(
                test_lungbeat
            )
        )


        # ----------------------------------------------------
        # Compare 0.50 and optimized threshold
        # ----------------------------------------------------

        metrics_050 = (
            calculate_metrics(
                test_subjects_df,
                0.50
            )
        )


        metrics_optimal = (
            calculate_metrics(
                test_subjects_df,
                threshold
            )
        )


        print(
            "\nValidation subjects:",
            len(
                validation_subjects
            )
        )

        print(
            "Selected threshold:",
            f"{threshold:.4f}"
        )


        print(
            "\nTEST — threshold 0.50"
        )

        print(
            f"Accuracy    : "
            f"{metrics_050['accuracy']:.4f}"
        )

        print(
            f"Sensitivity : "
            f"{metrics_050['sensitivity']:.4f}"
        )

        print(
            f"Specificity : "
            f"{metrics_050['specificity']:.4f}"
        )


        print(
            "\nTEST — validation-optimized threshold"
        )

        print(
            f"Accuracy    : "
            f"{metrics_optimal['accuracy']:.4f}"
        )

        print(
            f"Balanced Acc: "
            f"{metrics_optimal['balanced_accuracy']:.4f}"
        )

        print(
            f"Sensitivity : "
            f"{metrics_optimal['sensitivity']:.4f}"
        )

        print(
            f"Specificity : "
            f"{metrics_optimal['specificity']:.4f}"
        )

        print(
            f"F1          : "
            f"{metrics_optimal['f1']:.4f}"
        )

        print(
            f"MCC         : "
            f"{metrics_optimal['mcc']:.4f}"
        )

        print(
            f"AUC         : "
            f"{metrics_optimal['roc_auc']:.4f}"
        )


        # ----------------------------------------------------
        # Save test subject predictions
        # ----------------------------------------------------

        test_subjects_df[
            "fold"
        ] = fold

        test_subjects_df[
            "threshold"
        ] = threshold

        test_subjects_df[
            "prediction_050"
        ] = (
            test_subjects_df[
                "probability_ILD"
            ] >= 0.50
        ).astype(int)

        test_subjects_df[
            "prediction_optimized"
        ] = (
            test_subjects_df[
                "probability_ILD"
            ] >= threshold
        ).astype(int)


        prediction_path = os.path.join(
            RESULT_ROOT,
            f"fold_{fold}_threshold_analysis_predictions.csv"
        )


        test_subjects_df.to_csv(
            prediction_path,
            index=False
        )


        # ----------------------------------------------------
        # Store results
        # ----------------------------------------------------

        result = {
            "fold":
                fold,

            "threshold":
                threshold
        }


        for key, value in (
            metrics_optimal.items()
        ):

            if key != "threshold":

                result[
                    f"optimized_{key}"
                ] = value


        for key, value in (
            metrics_050.items()
        ):

            if key != "threshold":

                result[
                    f"fixed050_{key}"
                ] = value


        fold_results.append(
            result
        )


        pooled_predictions.append(
            test_subjects_df
        )


    # ========================================================
    # POOLED OOF ANALYSIS
    # ========================================================

    pooled = pd.concat(
        pooled_predictions,
        ignore_index=True
    )


    if (
        pooled[
            "subject_id"
        ]
        .value_counts()
        .max()
        != 1
    ):

        raise RuntimeError(
            "A subject appears more than "
            "once in pooled predictions."
        )


    # --------------------------------------------------------
    # Fixed 0.50
    # --------------------------------------------------------

    pooled_fixed = (
        calculate_metrics(
            pooled.rename(
                columns={
                    "probability_ILD":
                        "probability_ILD"
                }
            ),
            0.50
        )
    )


    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Each fold has its own validation-selected threshold.
    # We therefore use the fold-specific predictions already
    # stored in prediction_optimized.
    # --------------------------------------------------------

    pooled_true = (
        pooled[
            "true_label"
        ].values
    )

    pooled_pred = (
        pooled[
            "prediction_optimized"
        ].values
    )

    pooled_prob = (
        pooled[
            "probability_ILD"
        ].values
    )


    cm = confusion_matrix(
        pooled_true,
        pooled_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = (
        cm.ravel()
    )


    pooled_specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0
    )


    pooled_optimized = {

        "accuracy":
            accuracy_score(
                pooled_true,
                pooled_pred
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                pooled_true,
                pooled_pred
            ),

        "precision":
            precision_score(
                pooled_true,
                pooled_pred,
                zero_division=0
            ),

        "sensitivity":
            recall_score(
                pooled_true,
                pooled_pred,
                zero_division=0
            ),

        "specificity":
            pooled_specificity,

        "f1":
            f1_score(
                pooled_true,
                pooled_pred,
                zero_division=0
            ),

        "mcc":
            matthews_corrcoef(
                pooled_true,
                pooled_pred
            ),

        "kappa":
            cohen_kappa_score(
                pooled_true,
                pooled_pred
            ),

        "roc_auc":
            roc_auc_score(
                pooled_true,
                pooled_prob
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


    # ========================================================
    # SAVE
    # ========================================================

    fold_results_df = pd.DataFrame(
        fold_results
    )


    fold_results_path = os.path.join(
        RESULT_ROOT,
        "threshold_analysis_fold_results.csv"
    )


    fold_results_df.to_csv(
        fold_results_path,
        index=False
    )


    pooled_path = os.path.join(
        RESULT_ROOT,
        "threshold_analysis_pooled_predictions.csv"
    )


    pooled.to_csv(
        pooled_path,
        index=False
    )


    pooled_metrics_df = pd.DataFrame(
        [
            pooled_optimized
        ]
    )


    pooled_metrics_path = os.path.join(
        RESULT_ROOT,
        "threshold_analysis_final_pooled_metrics.csv"
    )


    pooled_metrics_df.to_csv(
        pooled_metrics_path,
        index=False
    )


    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print()
    print("=" * 80)
    print("THRESHOLD ANALYSIS — FINAL")
    print("=" * 80)

    print(
        "\nPooled subject count:",
        len(pooled)
    )


    print(
        "\nFixed threshold = 0.50"
    )

    for key, value in (
        pooled_fixed.items()
    ):

        print(
            f"{key:22s}: {value}"
        )


    print(
        "\nValidation-optimized "
        "fold-specific thresholds"
    )

    for key, value in (
        pooled_optimized.items()
    ):

        print(
            f"{key:22s}: {value}"
        )


    print(
        "\nFold thresholds:"
    )

    print(
        fold_results_df[
            [
                "fold",
                "threshold"
            ]
        ].to_string(
            index=False
        )
    )


    print()
    print(
        "Saved:"
    )

    print(
        fold_results_path
    )

    print(
        pooled_metrics_path
    )

    print()
    print("=" * 80)
    print("THRESHOLD ANALYSIS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":

    main()