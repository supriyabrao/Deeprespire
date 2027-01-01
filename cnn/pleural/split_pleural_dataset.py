import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"

# Actual Pleural master inventory
MASTER_CSV = r"C:\Users\supri\Desktop\pleural\pleural_master_inventory_corrected.csv"

# Pleural dataset outputs
OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "pleural"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

TARGET_LABELS = [
    "Normal",
    "Pleural_abnormality"
]


# ============================================================
# LOAD MASTER INVENTORY
# ============================================================

print("=" * 70)
print("PLEURAL DATASET SPLITTING")
print("=" * 70)

print()
print("Project Root:")
print(PROJECT_ROOT)

print()
print("Master CSV:")
print(MASTER_CSV)

print(
    "Exists :",
    os.path.exists(MASTER_CSV)
)

if not os.path.exists(MASTER_CSV):

    raise FileNotFoundError(
        f"Master CSV not found:\n{MASTER_CSV}"
    )


# ============================================================
# READ MASTER CSV
# ============================================================

df = pd.read_csv(
    MASTER_CSV
)

print()
print(
    "Master Inventory Samples :",
    len(df)
)

print()
print("Master Inventory Columns:")

print(
    df.columns.tolist()
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "source",
    "target_candidate"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        "Missing required columns:\n"
        + "\n".join(missing_columns)
    )


# ============================================================
# KEEP ONLY PLEURAL + NORMAL
# ============================================================

df = df[
    df["target_candidate"].isin(
        TARGET_LABELS
    )
].copy()


df["target"] = df[
    "target_candidate"
]


print()
print("=" * 70)
print("SELECTED DATA")
print("=" * 70)

print()
print(
    "Total selected samples :",
    len(df)
)

print()
print("Class distribution:")

print(
    df["target"].value_counts()
)


# ============================================================
# SOURCE DISTRIBUTION
# ============================================================

print()
print("Source distribution:")

print(
    df.groupby(
        [
            "source",
            "target"
        ]
    ).size()
)


# ============================================================
# INITIALIZE SPLIT COLUMN
# ============================================================

df["split"] = ""


# ============================================================
# PART 1
# CLINICAL LUNG-SOUND DATASET
# ============================================================

clinical = df[
    df["source"]
    == "Clinical lung-sound dataset"
].copy()


print()
print("=" * 70)
print("CLINICAL LUNG-SOUND DATASET")
print("=" * 70)

print()
print(
    "Clinical samples :",
    len(clinical)
)

print()
print("Clinical distribution:")

print(
    clinical[
        "target"
    ].value_counts()
)


# ============================================================
# CHECK REQUIRED CLINICAL ID COLUMN
# ============================================================

if "patient_or_case_id" not in clinical.columns:

    raise ValueError(
        "Column 'patient_or_case_id' is required "
        "for leakage-safe Clinical dataset splitting."
    )


# ============================================================
# CLINICAL PLEURAL CASES
# ============================================================

pleural_clinical = clinical[
    clinical["target"]
    == "Pleural_abnormality"
].copy()


print()
print("Clinical Pleural recordings:")

columns_to_show = [
    "patient_or_case_id"
]

if "recording_id" in pleural_clinical.columns:

    columns_to_show.append(
        "recording_id"
    )

if "file_name" in pleural_clinical.columns:

    columns_to_show.append(
        "file_name"
    )


print(
    pleural_clinical[
        columns_to_show
    ].to_string(
        index=False
    )
)


clinical_pleural_cases = sorted(
    pleural_clinical[
        "patient_or_case_id"
    ]
    .dropna()
    .unique()
)


print()
print(
    "Independent Clinical Pleural cases :",
    clinical_pleural_cases
)


# ============================================================
# IMPORTANT
#
# We expect two independent Pleural Effusion cases.
#
# All BP / DP / EP recordings belonging to the same
# case MUST remain in the same split.
# ============================================================

if len(clinical_pleural_cases) != 2:

    raise ValueError(
        "Expected exactly 2 independent Clinical "
        "Pleural cases, but found "
        f"{len(clinical_pleural_cases)}:\n"
        f"{clinical_pleural_cases}"
    )


# ============================================================
# CLINICAL PLEURAL SPLIT
# ============================================================

train_case = clinical_pleural_cases[0]

test_case = clinical_pleural_cases[1]


print()
print(
    "Clinical Pleural case assigned to TRAIN :",
    train_case
)

print(
    "Clinical Pleural case assigned to TEST  :",
    test_case
)


df.loc[
    (
        df["source"]
        == "Clinical lung-sound dataset"
    )
    &
    (
        df["patient_or_case_id"]
        == train_case
    ),
    "split"
] = "train"


df.loc[
    (
        df["source"]
        == "Clinical lung-sound dataset"
    )
    &
    (
        df["patient_or_case_id"]
        == test_case
    ),
    "split"
] = "test"


# ============================================================
# CLINICAL NORMAL CASES
# ============================================================

clinical_normal = clinical[
    clinical["target"]
    == "Normal"
].copy()


normal_cases = (
    clinical_normal[
        "patient_or_case_id"
    ]
    .dropna()
    .unique()
)


normal_cases = np.asarray(
    normal_cases
)


print()
print(
    "Independent Clinical Normal cases :",
    len(normal_cases)
)


# ============================================================
# DETERMINISTIC SHUFFLE
# ============================================================

rng = np.random.RandomState(
    RANDOM_STATE
)

rng.shuffle(
    normal_cases
)


n_normal = len(
    normal_cases
)


# Approximately 70 / 15 / 15
n_test = max(
    1,
    round(
        n_normal * 0.15
    )
)

n_val = max(
    1,
    round(
        n_normal * 0.15
    )
)


normal_test_cases = normal_cases[
    :n_test
]

normal_val_cases = normal_cases[
    n_test:n_test + n_val
]

normal_train_cases = normal_cases[
    n_test + n_val:
]


# ============================================================
# ASSIGN CLINICAL NORMAL SPLITS
# ============================================================

df.loc[
    (
        df["source"]
        == "Clinical lung-sound dataset"
    )
    &
    (
        df["patient_or_case_id"]
        .isin(
            normal_train_cases
        )
    ),
    "split"
] = "train"


df.loc[
    (
        df["source"]
        == "Clinical lung-sound dataset"
    )
    &
    (
        df["patient_or_case_id"]
        .isin(
            normal_val_cases
        )
    ),
    "split"
] = "validation"


df.loc[
    (
        df["source"]
        == "Clinical lung-sound dataset"
    )
    &
    (
        df["patient_or_case_id"]
        .isin(
            normal_test_cases
        )
    ),
    "split"
] = "test"


# ============================================================
# PART 2
# HLS-CMDS
# ============================================================

hls = df[
    df["source"]
    == "HLS-CMDS"
].copy()


print()
print("=" * 70)
print("HLS-CMDS")
print("=" * 70)

print()
print(
    "HLS samples :",
    len(hls)
)

print()
print("HLS distribution:")

print(
    hls[
        "target"
    ].value_counts()
)


# ============================================================
# CHECK HLS RECORDING ID
# ============================================================

if "recording_id" not in hls.columns:

    raise ValueError(
        "Column 'recording_id' is required "
        "for leakage-safe HLS-CMDS splitting."
    )


# ============================================================
# HLS GROUPING
#
# Every recording_id remains in one split.
# ============================================================

hls_group_df = (
    hls.groupby(
        "recording_id"
    )[
        "target"
    ]
    .first()
    .reset_index()
)


print()
print(
    "Unique HLS recording groups :",
    len(hls_group_df)
)


# ============================================================
# HLS TRAIN / TEMP
# ============================================================

hls_train_groups, hls_temp_groups = (
    train_test_split(
        hls_group_df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=hls_group_df["target"]
    )
)


# ============================================================
# HLS VALIDATION / TEST
# ============================================================

hls_val_groups, hls_test_groups = (
    train_test_split(
        hls_temp_groups,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=hls_temp_groups["target"]
    )
)


# ============================================================
# ASSIGN HLS TRAIN
# ============================================================

df.loc[
    (
        df["source"]
        == "HLS-CMDS"
    )
    &
    (
        df["recording_id"].isin(
            hls_train_groups[
                "recording_id"
            ]
        )
    ),
    "split"
] = "train"


# ============================================================
# ASSIGN HLS VALIDATION
# ============================================================

df.loc[
    (
        df["source"]
        == "HLS-CMDS"
    )
    &
    (
        df["recording_id"].isin(
            hls_val_groups[
                "recording_id"
            ]
        )
    ),
    "split"
] = "validation"


# ============================================================
# ASSIGN HLS TEST
# ============================================================

df.loc[
    (
        df["source"]
        == "HLS-CMDS"
    )
    &
    (
        df["recording_id"].isin(
            hls_test_groups[
                "recording_id"
            ]
        )
    ),
    "split"
] = "test"


# ============================================================
# VERIFY ALL SAMPLES ASSIGNED
# ============================================================

print()
print("=" * 70)
print("VERIFYING SPLIT")
print("=" * 70)


unassigned = df[
    df["split"]
    == ""
]


print()
print(
    "Unassigned samples :",
    len(unassigned)
)


if len(unassigned) > 0:

    print()
    print(
        unassigned[
            [
                "source",
                "target"
            ]
        ]
    )

    raise ValueError(
        "Some samples were not assigned to "
        "train / validation / test."
    )


# ============================================================
# OVERALL DISTRIBUTION
# ============================================================

print()
print("=" * 70)
print("OVERALL SPLIT DISTRIBUTION")
print("=" * 70)

overall_distribution = (
    df.groupby(
        [
            "split",
            "target"
        ]
    )
    .size()
    .unstack(
        fill_value=0
    )
)


overall_distribution["Total"] = (
    overall_distribution.sum(
        axis=1
    )
)


print()
print(
    overall_distribution
)


# ============================================================
# SOURCE-WISE DISTRIBUTION
# ============================================================

print()
print("=" * 70)
print("SOURCE-WISE SPLIT DISTRIBUTION")
print("=" * 70)

source_distribution = (
    df.groupby(
        [
            "source",
            "split",
            "target"
        ]
    )
    .size()
)


print()
print(
    source_distribution
)


# ============================================================
# LEAKAGE CHECK — CLINICAL CASES
# ============================================================

clinical_check = (
    df[
        df["source"]
        == "Clinical lung-sound dataset"
    ]
    .groupby(
        "patient_or_case_id"
    )[
        "split"
    ]
    .nunique()
)


clinical_leakage = (
    clinical_check
    > 1
)


print()
print(
    "Clinical case leakage groups :",
    int(
        clinical_leakage.sum()
    )
)


if clinical_leakage.sum() > 0:

    raise ValueError(
        "Clinical case leakage detected."
    )


# ============================================================
# LEAKAGE CHECK — HLS RECORDINGS
# ============================================================

hls_check = (
    df[
        df["source"]
        == "HLS-CMDS"
    ]
    .groupby(
        "recording_id"
    )[
        "split"
    ]
    .nunique()
)


hls_leakage = (
    hls_check
    > 1
)


print(
    "HLS recording leakage groups :",
    int(
        hls_leakage.sum()
    )
)


if hls_leakage.sum() > 0:

    raise ValueError(
        "HLS-CMDS recording leakage detected."
    )


# ============================================================
# ADD SPLIT ORDER
# ============================================================

split_order = {
    "train": 0,
    "validation": 1,
    "test": 2
}

df["_split_order"] = (
    df["split"]
    .map(split_order)
)

df = df.sort_values(
    [
        "_split_order",
        "source",
        "target"
    ]
)

df = df.drop(
    columns=[
        "_split_order"
    ]
)


# ============================================================
# SAVE MASTER SPLIT
# ============================================================

MASTER_SPLIT = os.path.join(
    OUTPUT_DIR,
    "pleural_master_split.csv"
)


df.to_csv(
    MASTER_SPLIT,
    index=False
)


# ============================================================
# SAVE INDIVIDUAL SPLITS
# ============================================================

for split_name in [
    "train",
    "validation",
    "test"
]:

    split_df = df[
        df["split"]
        == split_name
    ].copy()

    output_path = os.path.join(
        OUTPUT_DIR,
        f"{split_name}.csv"
    )

    split_df.to_csv(
        output_path,
        index=False
    )


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_path = os.path.join(
    OUTPUT_DIR,
    "split_summary.csv"
)


overall_distribution.to_csv(
    summary_path
)


# ============================================================
# FINAL FILE INFORMATION
# ============================================================

print()
print("=" * 70)
print("PLEURAL SPLIT COMPLETED")
print("=" * 70)

print()
print(
    "Master split:"
)

print(
    MASTER_SPLIT
)

print()
print(
    "Train:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "train.csv"
    )
)

print()
print(
    "Validation:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "validation.csv"
    )
)

print()
print(
    "Test:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "test.csv"
    )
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
    "Clinical case leakage groups : 0"
)

print(
    "HLS recording leakage groups : 0"
)

print()
print(
    "NO DATA LEAKAGE DETECTED"
)

print()
print(
    "Next step: verify the split counts "
    "before starting audio preprocessing."
)