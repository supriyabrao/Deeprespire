import os
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from torchvision.models import resnet18

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    cohen_kappa_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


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

TEST_CSV = os.path.join(
    DATASET_ROOT,
    "test_logmel_manifest.csv"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "pleural",
    "resnet18",
    "best_resnet18_pleural.pth"
)

RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "results",
    "Pleural",
    "ResNet18"
)

os.makedirs(
    RESULT_ROOT,
    exist_ok=True
)


# ============================================================
# OUTPUT FILES
# ============================================================

PREDICTIONS_PATH = os.path.join(
    RESULT_ROOT,
    "resnet18_pleural_test_predictions.csv"
)

METRICS_PATH = os.path.join(
    RESULT_ROOT,
    "resnet18_pleural_test_metrics.csv"
)

CONFUSION_PATH = os.path.join(
    RESULT_ROOT,
    "resnet18_pleural_confusion_matrix.csv"
)

CLASS_METRICS_PATH = os.path.join(
    RESULT_ROOT,
    "resnet18_pleural_class_metrics.csv"
)

REPORT_PATH = os.path.join(
    RESULT_ROOT,
    "resnet18_pleural_classification_report.txt"
)


# ============================================================
# CONFIGURATION
# ============================================================

N_MELS = 128
EXPECTED_TIME = 63

BATCH_SIZE = 32

NUM_CLASSES = 2

CLASS_NAMES = [
    "Normal",
    "Pleural_abnormality"
]

CLASS_TO_INDEX = {
    "Normal": 0,
    "Pleural_abnormality": 1
}


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


print()
print("=" * 70)
print("PLEURAL RESNET18 TEST EVALUATION")
print("=" * 70)

print()
print("Device :", DEVICE)

print()
print("Test CSV:")
print(TEST_CSV)

print(
    "Exists :",
    os.path.exists(TEST_CSV)
)

print()
print("Model:")
print(MODEL_PATH)

print(
    "Exists :",
    os.path.exists(MODEL_PATH)
)


# ============================================================
# FILE CHECKS
# ============================================================

if not os.path.exists(
    TEST_CSV
):

    raise FileNotFoundError(
        f"Test CSV not found:\n"
        f"{TEST_CSV}"
    )


if not os.path.exists(
    MODEL_PATH
):

    raise FileNotFoundError(
        f"ResNet18 model not found:\n"
        f"{MODEL_PATH}"
    )


# ============================================================
# TEST DATASET
# ============================================================

class PleuralTestDataset(
    Dataset
):

    def __init__(
        self,
        csv_path
    ):

        self.df = pd.read_csv(
            csv_path
        )


        # ----------------------------------------------------
        # TEST SPLIT SAFETY CHECK
        # ----------------------------------------------------

        if "split" in self.df.columns:

            invalid = self.df[
                self.df["split"].astype(str)
                != "test"
            ]

            if len(invalid) > 0:

                raise ValueError(
                    "Test manifest contains "
                    "non-test samples."
                )


        self.labels = []


        for label in self.df[
            "target"
        ]:

            if label not in CLASS_TO_INDEX:

                raise ValueError(
                    f"Unknown target label: {label}"
                )


            self.labels.append(
                CLASS_TO_INDEX[
                    label
                ]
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


        feature_path = os.path.join(
            FEATURE_ROOT,
            str(
                row[
                    "feature_path"
                ]
            )
        )


        if not os.path.exists(
            feature_path
        ):

            raise FileNotFoundError(
                f"Feature not found:\n"
                f"{feature_path}"
            )


        feature = np.load(
            feature_path
        )


        if feature.shape != (
            N_MELS,
            EXPECTED_TIME
        ):

            raise ValueError(
                f"Unexpected feature shape "
                f"{feature.shape}\n"
                f"Expected: "
                f"({N_MELS}, {EXPECTED_TIME})\n"
                f"{feature_path}"
            )


        feature = feature.astype(
            np.float32
        )


        # ----------------------------------------------------
        # ResNet18 expects 3 channels.
        #
        # Same preprocessing used during training:
        #
        # [128, 63]
        #
        # →
        #
        # [3, 128, 63]
        # ----------------------------------------------------

        feature = np.stack(
            [
                feature,
                feature,
                feature
            ],
            axis=0
        )


        feature = torch.tensor(
            feature,
            dtype=torch.float32
        )


        label = torch.tensor(
            self.labels[
                index
            ],
            dtype=torch.long
        )


        return feature, label


# ============================================================
# CREATE TEST DATASET
# ============================================================

test_dataset = PleuralTestDataset(
    TEST_CSV
)


test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


print()
print(
    "Testing Samples :",
    len(test_dataset)
)


print()
print(
    "Test Distribution:"
)

print(
    test_dataset.df[
        "target"
    ].value_counts()
)


# ============================================================
# TEST SIZE VERIFICATION
# ============================================================

if len(test_dataset) != 501:

    print()
    print(
        "WARNING:"
    )

    print(
        f"Expected 501 test samples, "
        f"found {len(test_dataset)}."
    )

else:

    print()
    print(
        "TEST SET VERIFIED SUCCESSFULLY"
    )


# ============================================================
# CREATE RESNET18 ARCHITECTURE
# ============================================================

model = resnet18(
    weights=None
)


# ------------------------------------------------------------
# Same classifier used during training
# ------------------------------------------------------------

in_features = (
    model.fc.in_features
)


model.fc = nn.Sequential(

    nn.Dropout(
        p=0.4
    ),

    nn.Linear(
        in_features,
        NUM_CLASSES
    )

)


model = model.to(
    DEVICE
)


# ============================================================
# LOAD BEST CHECKPOINT
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)


if (
    isinstance(
        checkpoint,
        dict
    )
    and
    "model_state_dict"
    in checkpoint
):

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )


    best_epoch = checkpoint.get(
        "epoch",
        "Unknown"
    )


    best_val_accuracy = (
        checkpoint.get(
            "best_val_accuracy",
            np.nan
        )
    )


else:

    model.load_state_dict(
        checkpoint
    )


    best_epoch = "Unknown"

    best_val_accuracy = np.nan


model.eval()


print()
print(
    "Model Loaded Successfully"
)

print(
    "Best Epoch :",
    best_epoch
)


if not np.isnan(
    best_val_accuracy
):

    print(
        "Best Validation Accuracy :",
        f"{best_val_accuracy * 100:.2f}%"
    )


# ============================================================
# INFERENCE
# ============================================================

predictions = []

targets = []

probabilities = []


print()
print(
    "Running test inference..."
)


with torch.no_grad():

    for inputs, labels in test_loader:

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


        preds = torch.argmax(
            probs,
            dim=1
        )


        predictions.extend(
            preds.cpu().numpy()
        )


        targets.extend(
            labels.numpy()
        )


        probabilities.extend(
            probs.cpu().numpy()
        )


y_pred = np.asarray(
    predictions
)

y_test = np.asarray(
    targets
)

y_prob = np.asarray(
    probabilities
)


print()
print(
    "Inference Completed Successfully"
)

print(
    "Prediction Shape :",
    y_pred.shape
)

print(
    "Probability Shape :",
    y_prob.shape
)

print(
    "Target Shape     :",
    y_test.shape
)


# ============================================================
# OVERALL METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)


precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)


recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)


f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)


balanced_accuracy = (
    balanced_accuracy_score(
        y_test,
        y_pred
    )
)


mcc = matthews_corrcoef(
    y_test,
    y_pred
)


cohen_kappa = cohen_kappa_score(
    y_test,
    y_pred
)


roc_auc = roc_auc_score(
    y_test,
    y_prob[:, 1]
)


# ============================================================
# PRINT OVERALL RESULTS
# ============================================================

print()
print("=" * 70)
print("RESNET18 TEST RESULTS")
print("=" * 70)

print()

print(
    "Accuracy                 :",
    f"{accuracy:.4f}"
)

print(
    "Precision                :",
    f"{precision:.4f}"
)

print(
    "Recall                   :",
    f"{recall:.4f}"
)

print(
    "F1                       :",
    f"{f1:.4f}"
)

print(
    "Balanced Accuracy        :",
    f"{balanced_accuracy:.4f}"
)

print(
    "MCC                      :",
    f"{mcc:.4f}"
)

print(
    "Cohen Kappa              :",
    f"{cohen_kappa:.4f}"
)

print(
    "ROC-AUC                  :",
    f"{roc_auc:.4f}"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[
        0,
        1
    ]
)


cm_df = pd.DataFrame(

    cm,

    index=CLASS_NAMES,

    columns=CLASS_NAMES

)


print()
print(
    "Confusion Matrix:"
)

print(
    cm_df
)


# ============================================================
# CLASS-WISE RESULTS
# ============================================================

class_metrics = []


print()
print(
    "Class-wise Results:"
)


for class_index, class_name in enumerate(
    CLASS_NAMES
):

    tp = cm[
        class_index,
        class_index
    ]


    fn = (
        cm[
            class_index,
            :
        ].sum()
        -
        tp
    )


    fp = (
        cm[
            :,
            class_index
        ].sum()
        -
        tp
    )


    tn = (
        cm.sum()
        -
        tp
        -
        fn
        -
        fp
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


    class_precision = (

        tp / (tp + fp)

        if (tp + fp) > 0

        else 0.0

    )


    class_f1 = (

        2
        *
        class_precision
        *
        sensitivity
        /
        (
            class_precision
            +
            sensitivity
        )

        if (
            class_precision
            +
            sensitivity
        ) > 0

        else 0.0

    )


    print()
    print(
        class_name
    )

    print(
        "Sensitivity =",
        f"{sensitivity:.4f}"
    )

    print(
        "Specificity =",
        f"{specificity:.4f}"
    )

    print(
        "Precision   =",
        f"{class_precision:.4f}"
    )

    print(
        "F1          =",
        f"{class_f1:.4f}"
    )


    class_metrics.append({

        "class":
            class_name,

        "TP":
            tp,

        "TN":
            tn,

        "FP":
            fp,

        "FN":
            fn,

        "Sensitivity":
            sensitivity,

        "Specificity":
            specificity,

        "Precision":
            class_precision,

        "F1":
            class_f1,

        "Support":
            int(
                cm[
                    class_index,
                    :
                ].sum()
            )

    })


class_metrics_df = pd.DataFrame(
    class_metrics
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

classification_text = classification_report(

    y_test,

    y_pred,

    labels=[
        0,
        1
    ],

    target_names=CLASS_NAMES,

    digits=4,

    zero_division=0

)


print()
print(
    "Classification Report:"
)

print(
    classification_text
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_df = (
    test_dataset.df.copy()
)


prediction_df[
    "true_index"
] = y_test


prediction_df[
    "predicted_index"
] = y_pred


prediction_df[
    "true_label"
] = [

    CLASS_NAMES[
        value
    ]

    for value in y_test

]


prediction_df[
    "predicted_label"
] = [

    CLASS_NAMES[
        value
    ]

    for value in y_pred

]


prediction_df[
    "prob_normal"
] = y_prob[
    :,
    0
]


prediction_df[
    "prob_pleural_abnormality"
] = y_prob[
    :,
    1
]


prediction_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)


# ============================================================
# SAVE METRICS
# ============================================================

metrics_df = pd.DataFrame([{

    "model":
        "ResNet18",

    "best_epoch":
        best_epoch,

    "best_validation_accuracy":
        best_val_accuracy,

    "test_samples":
        len(test_dataset),

    "test_accuracy":
        accuracy,

    "test_precision_weighted":
        precision,

    "test_recall_weighted":
        recall,

    "test_f1_weighted":
        f1,

    "balanced_accuracy":
        balanced_accuracy,

    "MCC":
        mcc,

    "Cohen_Kappa":
        cohen_kappa,

    "ROC_AUC":
        roc_auc

}])


metrics_df.to_csv(
    METRICS_PATH,
    index=False
)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

cm_df.to_csv(
    CONFUSION_PATH
)


# ============================================================
# SAVE CLASS METRICS
# ============================================================

class_metrics_df.to_csv(
    CLASS_METRICS_PATH,
    index=False
)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        classification_text
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("=" * 70)
print("RESNET18 TEST EVALUATION COMPLETED")
print("=" * 70)

print()
print(
    "Results saved to:"
)

print(
    RESULT_ROOT
)

print()
print(
    "Predictions:"
)

print(
    PREDICTIONS_PATH
)

print()
print(
    "Metrics:"
)

print(
    METRICS_PATH
)

print()
print(
    "Confusion Matrix:"
)

print(
    CONFUSION_PATH
)

print()
print(
    "Class Metrics:"
)

print(
    CLASS_METRICS_PATH
)

print()
print(
    "Classification Report:"
)

print(
    REPORT_PATH
)

print()
print(
    "IMPORTANT:"
)

print(
    "This is the untouched test-set evaluation."
)

print(
    "Do not use test performance for model selection."
)