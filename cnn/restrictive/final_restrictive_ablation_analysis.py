from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# RESTRICTIVE LUNG FIBROSIS
# FINAL ABLATION / EXPERIMENT COMPARISON
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)


# ============================================================
# CURRENT THRESHOLD-CALIBRATED RESULTS
# ============================================================

THRESHOLD_ROOT = (
    PROJECT_ROOT
    / "results"
    / "Restrictive"
    / "CNN_BiLSTM_SYNTHETIC"
    / "threshold_analysis"
)

THRESHOLD_RESULTS = (
    THRESHOLD_ROOT
    / "threshold_calibrated_test_results.csv"
)

THRESHOLD_SUMMARY = (
    THRESHOLD_ROOT
    / "cross_fold_summary.csv"
)


# ============================================================
# SYNTHETIC MODEL RESULTS
# ============================================================

SYNTHETIC_ROOT = (
    PROJECT_ROOT
    / "results"
    / "Restrictive"
    / "CNN_BiLSTM_SYNTHETIC"
)


# ============================================================
# POSSIBLE REAL-ONLY RESULT LOCATIONS
#
# The script searches these automatically.
# ============================================================

REAL_ONLY_CANDIDATE_FILES = [

    PROJECT_ROOT
    / "results"
    / "Restrictive"
    / "CNN_BiLSTM"
    / "cross_fold_summary.csv",

    PROJECT_ROOT
    / "results"
    / "Restrictive"
    / "CNN_BiLSTM_REAL"
    / "cross_fold_summary.csv",

    PROJECT_ROOT
    / "results"
    / "Restrictive"
    / "CNN_BiLSTM_REAL_ONLY"
    / "cross_fold_summary.csv",

    PROJECT_ROOT
    / "results"
    / "Restrictive"
    / "real_only"
    / "cross_fold_summary.csv",

]


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "Restrictive"
    / "FINAL_ABLATION"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("RESTRICTIVE LUNG FIBROSIS")
print("FINAL ABLATION / EXPERIMENT COMPARISON")
print("=" * 80)

print(
    "\nProject:"
)

print(
    PROJECT_ROOT
)

print(
    "\nThreshold results:"
)

print(
    THRESHOLD_RESULTS
)


# ============================================================
# CHECK THRESHOLD RESULTS
# ============================================================

if not THRESHOLD_RESULTS.exists():

    raise FileNotFoundError(
        "\nThreshold result file not found:\n"
        f"{THRESHOLD_RESULTS}\n\n"
        "Run threshold_analysis.py first."
    )


threshold_df = pd.read_csv(
    THRESHOLD_RESULTS
)


# ============================================================
# DISPLAY THRESHOLD RESULTS
# ============================================================

print("\n")
print("=" * 80)
print("VALIDATION-CALIBRATED TEST RESULTS")
print("=" * 80)

print(
    threshold_df.to_string(
        index=False
    )
)


# ============================================================
# CALCULATE THRESHOLD SUMMARY
# ============================================================

METRICS = [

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


threshold_summary_rows = []

for metric in METRICS:

    if metric not in threshold_df.columns:

        continue

    values = (
        threshold_df[
            metric
        ]
        .astype(float)
    )

    threshold_summary_rows.append(
        {
            "experiment":
                "Synthetic + validation threshold",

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


threshold_summary = pd.DataFrame(
    threshold_summary_rows
)


# ============================================================
# THRESHOLD STABILITY
# ============================================================

if "selected_threshold" in threshold_df.columns:

    thresholds = (
        threshold_df[
            "selected_threshold"
        ]
        .astype(float)
    )

    threshold_stability = pd.DataFrame(
        [
            {
                "mean_threshold":
                    thresholds.mean(),

                "std_threshold":
                    thresholds.std(
                        ddof=1
                    ),

                "minimum_threshold":
                    thresholds.min(),

                "maximum_threshold":
                    thresholds.max(),

                "range":
                    thresholds.max()
                    -
                    thresholds.min()
            }
        ]
    )

else:

    threshold_stability = pd.DataFrame()


print("\n")
print("=" * 80)
print("THRESHOLD STABILITY")
print("=" * 80)

if not threshold_stability.empty:

    print(
        threshold_stability.to_string(
            index=False
        )
    )


# ============================================================
# SYNTHETIC MODEL: DEFAULT THRESHOLD
#
# We reconstruct the 0.50 result from the saved probability
# predictions if available.
# ============================================================

ALL_TEST_PREDICTIONS = (
    THRESHOLD_ROOT
    / "all_test_predictions.csv"
)

synthetic_default_rows = []


if ALL_TEST_PREDICTIONS.exists():

    prediction_df = pd.read_csv(
        ALL_TEST_PREDICTIONS
    )

    print("\n")
    print(
        "Found test probability file:"
    )

    print(
        ALL_TEST_PREDICTIONS
    )

    for fold, fold_df in (
        prediction_df
        .groupby("fold")
    ):

        y_true = (
            fold_df[
                "true_label"
            ]
            .astype(int)
            .to_numpy()
        )

        y_prob = (
            fold_df[
                "prob_fibrosis"
            ]
            .astype(float)
            .to_numpy()
        )

        y_pred = (
            y_prob >= 0.50
        ).astype(int)

        tn = np.sum(
            (y_true == 0)
            &
            (y_pred == 0)
        )

        fp = np.sum(
            (y_true == 0)
            &
            (y_pred == 1)
        )

        fn = np.sum(
            (y_true == 1)
            &
            (y_pred == 0)
        )

        tp = np.sum(
            (y_true == 1)
            &
            (y_pred == 1)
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

        balanced_accuracy = (
            sensitivity
            +
            specificity
        ) / 2

        accuracy = (
            (tp + tn)
            /
            len(y_true)
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0
            else 0.0
        )

        f1 = (
            2
            *
            precision
            *
            sensitivity
            /
            (
                precision
                +
                sensitivity
            )
            if (
                precision
                +
                sensitivity
            ) > 0
            else 0.0
        )

        denominator = np.sqrt(
            (
                tp + fp
            )
            *
            (
                tp + fn
            )
            *
            (
                tn + fp
            )
            *
            (
                tn + fn
            )
        )

        mcc = (
            (
                tp * tn
                -
                fp * fn
            )
            /
            denominator
            if denominator > 0
            else 0.0
        )

        from sklearn.metrics import (
            roc_auc_score,
            average_precision_score
        )

        roc_auc = roc_auc_score(
            y_true,
            y_prob
        )

        pr_auc = average_precision_score(
            y_true,
            y_prob
        )

        synthetic_default_rows.append(
            {
                "fold":
                    fold,

                "accuracy":
                    accuracy,

                "balanced_accuracy":
                    balanced_accuracy,

                "sensitivity":
                    sensitivity,

                "specificity":
                    specificity,

                "precision":
                    precision,

                "f1":
                    f1,

                "mcc":
                    mcc,

                "roc_auc":
                    roc_auc,

                "pr_auc":
                    pr_auc,

                "threshold":
                    0.50
            }
        )


synthetic_default_df = pd.DataFrame(
    synthetic_default_rows
)


# ============================================================
# PRINT DEFAULT THRESHOLD RESULTS
# ============================================================

print("\n")
print("=" * 80)
print("SYNTHETIC MODEL — DEFAULT 0.50 THRESHOLD")
print("=" * 80)

if not synthetic_default_df.empty:

    print(
        synthetic_default_df.to_string(
            index=False
        )
    )

else:

    print(
        "Probability file not found."
    )

    print(
        "Default-threshold reconstruction skipped."
    )


# ============================================================
# SYNTHETIC DEFAULT SUMMARY
# ============================================================

synthetic_default_summary_rows = []

if not synthetic_default_df.empty:

    for metric in METRICS:

        values = (
            synthetic_default_df[
                metric
            ]
            .astype(float)
        )

        synthetic_default_summary_rows.append(
            {
                "experiment":
                    "Synthetic + threshold 0.50",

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


synthetic_default_summary = pd.DataFrame(
    synthetic_default_summary_rows
)


# ============================================================
# REAL-ONLY RESULT SEARCH
# ============================================================

print("\n")
print("=" * 80)
print("SEARCHING FOR REAL-ONLY RESULTS")
print("=" * 80)

real_only_path = None

for candidate in REAL_ONLY_CANDIDATE_FILES:

    if candidate.exists():

        real_only_path = candidate

        break


# Also search recursively if the expected paths did not work.

if real_only_path is None:

    result_root = (
        PROJECT_ROOT
        / "results"
        / "Restrictive"
    )

    if result_root.exists():

        candidates = list(
            result_root.rglob(
                "cross_fold_summary.csv"
            )
        )

        for candidate in candidates:

            candidate_string = (
                str(candidate)
                .lower()
            )

            if (
                "synthetic"
                not in candidate_string
                and
                "threshold"
                not in candidate_string
                and
                "final_ablation"
                not in candidate_string
            ):

                real_only_path = candidate

                break


if real_only_path is not None:

    print(
        "\nReal-only result found:"
    )

    print(
        real_only_path
    )

    real_only_df = pd.read_csv(
        real_only_path
    )

else:

    print(
        "\nNo real-only summary CSV was found."
    )

    print(
        "This is NOT an error."
    )

    print(
        "The real-only experiment will simply be "
        "left out of the automatic comparison."
    )

    real_only_df = pd.DataFrame()


# ============================================================
# NORMALIZE REAL-ONLY SUMMARY
# ============================================================

real_only_summary = pd.DataFrame()

if not real_only_df.empty:

    required = {
        "metric",
        "mean",
        "std"
    }

    if required.issubset(
        set(
            real_only_df.columns
        )
    ):

        real_only_summary = (
            real_only_df[
                [
                    "metric",
                    "mean",
                    "std"
                ]
            ]
            .copy()
        )

        real_only_summary[
            "experiment"
        ] = "Real-only CNN-BiLSTM"

        real_only_summary = (
            real_only_summary[
                [
                    "experiment",
                    "metric",
                    "mean",
                    "std"
                ]
            ]
        )


# ============================================================
# COMBINE EXPERIMENTS
# ============================================================

comparison_parts = []

if not synthetic_default_summary.empty:

    comparison_parts.append(
        synthetic_default_summary
    )

comparison_parts.append(
    threshold_summary
)

if not real_only_summary.empty:

    comparison_parts.append(
        real_only_summary
    )


comparison_df = pd.concat(
    comparison_parts,
    ignore_index=True
)


# ============================================================
# SAVE COMPARISON
# ============================================================

comparison_df.to_csv(
    OUTPUT_ROOT
    / "final_experiment_comparison.csv",
    index=False
)

threshold_summary.to_csv(
    OUTPUT_ROOT
    / "threshold_calibrated_summary.csv",
    index=False
)

if not synthetic_default_summary.empty:

    synthetic_default_summary.to_csv(
        OUTPUT_ROOT
        / "synthetic_default_threshold_summary.csv",
        index=False
    )


# ============================================================
# CREATE WIDE TABLE
# ============================================================

wide_rows = []

for metric in METRICS:

    row = {
        "metric":
            metric
    }

    for experiment in (
        comparison_df[
            "experiment"
        ]
        .unique()
    ):

        subset = comparison_df[
            (
                comparison_df[
                    "experiment"
                ]
                ==
                experiment
            )
            &
            (
                comparison_df[
                    "metric"
                ]
                ==
                metric
            )
        ]

        if len(subset) == 0:

            continue

        value = float(
            subset.iloc[0][
                "mean"
            ]
        )

        std = float(
            subset.iloc[0][
                "std"
            ]
        )

        row[
            experiment
            +
            "_mean"
        ] = value

        row[
            experiment
            +
            "_std"
        ] = std

    wide_rows.append(
        row
    )


wide_df = pd.DataFrame(
    wide_rows
)

wide_df.to_csv(
    OUTPUT_ROOT
    / "final_experiment_comparison_wide.csv",
    index=False
)


# ============================================================
# DETERMINE BEST EXPERIMENT PER METRIC
# ============================================================

best_rows = []

for metric in METRICS:

    subset = comparison_df[
        comparison_df[
            "metric"
        ]
        ==
        metric
    ].copy()

    if subset.empty:

        continue

    # Higher is better for all metrics used here.
    best_index = (
        subset[
            "mean"
        ]
        .astype(float)
        .idxmax()
    )

    best = subset.loc[
        best_index
    ]

    best_rows.append(
        {
            "metric":
                metric,

            "best_experiment":
                best[
                    "experiment"
                ],

            "mean":
                best[
                    "mean"
                ],

            "std":
                best[
                    "std"
                ]
        }
    )


best_df = pd.DataFrame(
    best_rows
)

best_df.to_csv(
    OUTPUT_ROOT
    / "best_experiment_by_metric.csv",
    index=False
)


# ============================================================
# CREATE INTERPRETATION FLAGS
# ============================================================

flags = []


# ------------------------------------------------------------
# Threshold instability
# ------------------------------------------------------------

if not threshold_stability.empty:

    threshold_range = float(
        threshold_stability.iloc[0][
            "range"
        ]
    )

    if threshold_range >= 0.15:

        flags.append(
            {
                "issue":
                    "Threshold instability",

                "result":
                    f"Threshold range = "
                    f"{threshold_range:.2f}",

                "interpretation":
                    "Probability calibration varies substantially "
                    "between folds."
            }
        )


# ------------------------------------------------------------
# Specificity
# ------------------------------------------------------------

threshold_specificity = (
    threshold_df[
        "specificity"
    ]
    .mean()
)

if threshold_specificity < 0.70:

    flags.append(
        {
            "issue":
                "Low specificity",

            "result":
                f"Mean specificity = "
                f"{threshold_specificity:.3f}",

            "interpretation":
                "Threshold calibration increases fibrosis "
                "detection but generates many false positives."
        }
    )


# ------------------------------------------------------------
# Balanced accuracy
# ------------------------------------------------------------

threshold_ba = (
    threshold_df[
        "balanced_accuracy"
    ]
    .mean()
)

if threshold_ba < 0.70:

    flags.append(
        {
            "issue":
                "Limited overall discrimination",

            "result":
                f"Mean balanced accuracy = "
                f"{threshold_ba:.3f}",

            "interpretation":
                "Current model does not yet provide strong "
                "subject-level classification."
        }
    )


# ------------------------------------------------------------
# MCC
# ------------------------------------------------------------

threshold_mcc = (
    threshold_df[
        "mcc"
    ]
    .mean()
)

if threshold_mcc < 0.40:

    flags.append(
        {
            "issue":
                "Weak agreement",

            "result":
                f"Mean MCC = "
                f"{threshold_mcc:.3f}",

            "interpretation":
                "Predictions remain unreliable despite "
                "improved sensitivity."
        }
    )


flags_df = pd.DataFrame(
    flags
)

flags_df.to_csv(
    OUTPUT_ROOT
    / "methodological_flags.csv",
    index=False
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n")
print("=" * 80)
print("FINAL EXPERIMENT COMPARISON")
print("=" * 80)

print(
    comparison_df.to_string(
        index=False
    )
)


print("\n")
print("=" * 80)
print("WIDE COMPARISON")
print("=" * 80)

print(
    wide_df.to_string(
        index=False
    )
)


print("\n")
print("=" * 80)
print("BEST EXPERIMENT BY METRIC")
print("=" * 80)

print(
    best_df.to_string(
        index=False
    )
)


print("\n")
print("=" * 80)
print("METHODOLOGICAL FLAGS")
print("=" * 80)

if flags_df.empty:

    print(
        "No automatic warning flags."
    )

else:

    print(
        flags_df.to_string(
            index=False
        )
    )


print("\n")
print("=" * 80)
print("FINAL INTERPRETATION")
print("=" * 80)

print(
    "\nThe threshold-calibrated model should NOT be "
    "selected solely because sensitivity increased."
)

print(
    "Balanced accuracy, specificity, MCC and "
    "cross-fold stability must also be considered."
)

print(
    "\nThe threshold analysis is an ablation experiment."
)

print(
    "It should not be used to repeatedly tune the "
    "test set."
)

print(
    "\nWith only four independent pure-fibrosis subjects, "
    "large fold-to-fold variation should be treated as "
    "a limitation rather than hidden."
)


print("\n")
print("=" * 80)
print("FILES SAVED")
print("=" * 80)

print(
    OUTPUT_ROOT
    / "final_experiment_comparison.csv"
)

print(
    OUTPUT_ROOT
    / "final_experiment_comparison_wide.csv"
)

print(
    OUTPUT_ROOT
    / "best_experiment_by_metric.csv"
)

print(
    OUTPUT_ROOT
    / "methodological_flags.csv"
)

print("\nDONE.")