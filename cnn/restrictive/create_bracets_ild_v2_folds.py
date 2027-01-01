from pathlib import Path
import pandas as pd


# ============================================================
# BRACETS ILD V2 — OFFICIAL SUBJECT-LEVEL FOLDS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "restrictive"
    / "bracets_ild_v2"
)

MANIFEST_PATH = (
    DATASET_ROOT
    / "bracets_ild_v2_logmel_manifest.csv"
)

SUBJECT_FOLD_PATH = (
    DATASET_ROOT
    / "bracets_ild_v2_subject_folds.csv"
)


# ============================================================
# LOAD
# ============================================================

manifest = pd.read_csv(
    MANIFEST_PATH
)

subject_folds = pd.read_csv(
    SUBJECT_FOLD_PATH
)

manifest["subject_id"] = (
    manifest["subject_id"]
    .astype(str)
    .str.zfill(2)
)

subject_folds["SubjectID"] = (
    subject_folds["SubjectID"]
    .astype(str)
    .str.zfill(2)
)


# ============================================================
# CHECK SUBJECT COVERAGE
# ============================================================

manifest_subjects = set(
    manifest["subject_id"]
)

fold_subjects = set(
    subject_folds["SubjectID"]
)

missing_subjects = (
    manifest_subjects
    - fold_subjects
)

if missing_subjects:

    raise RuntimeError(
        "Subjects missing from official "
        f"fold file: {sorted(missing_subjects)}"
    )


# ============================================================
# CHECK DUPLICATES
# ============================================================

if subject_folds[
    "SubjectID"
].duplicated().any():

    raise RuntimeError(
        "Duplicate SubjectID found "
        "in official fold file."
    )


# ============================================================
# CREATE FOLD DIRECTORIES
# ============================================================

for fold in range(1, 6):

    fold_root = (
        DATASET_ROOT
        / f"fold_{fold}"
    )

    (
        fold_root
        / "train"
    ).mkdir(
        parents=True,
        exist_ok=True
    )

    (
        fold_root
        / "test"
    ).mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# CREATE OFFICIAL FOLDS
# ============================================================

for fold in range(1, 6):

    fold_column = f"Fold{fold}"

    fold_info = subject_folds[
        [
            "SubjectID",
            "Diagnosis",
            "label",
            fold_column
        ]
    ].copy()

    train_subjects = set(
        fold_info[
            fold_info[fold_column]
            == "Train"
        ]["SubjectID"]
    )

    test_subjects = set(
        fold_info[
            fold_info[fold_column]
            == "Test"
        ]["SubjectID"]
    )

    # --------------------------------------------------------
    # Leakage check
    # --------------------------------------------------------

    overlap = (
        train_subjects
        & test_subjects
    )

    if overlap:

        raise RuntimeError(
            f"Fold {fold}: "
            f"TRAIN/TEST overlap: {overlap}"
        )

    # --------------------------------------------------------
    # Extract LungBeat records
    # --------------------------------------------------------

    train_df = manifest[
        manifest[
            "subject_id"
        ].isin(
            train_subjects
        )
    ].copy()

    test_df = manifest[
        manifest[
            "subject_id"
        ].isin(
            test_subjects
        )
    ].copy()

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    fold_root = (
        DATASET_ROOT
        / f"fold_{fold}"
    )

    train_path = (
        fold_root
        / "train"
        / "train_logmel_manifest.csv"
    )

    test_path = (
        fold_root
        / "test"
        / "test_logmel_manifest.csv"
    )

    train_df.to_csv(
        train_path,
        index=False
    )

    test_df.to_csv(
        test_path,
        index=False
    )

    # --------------------------------------------------------
    # Subject-level summary
    # --------------------------------------------------------

    train_subject_labels = (
        fold_info[
            fold_info[fold_column]
            == "Train"
        ]
        [
            [
                "SubjectID",
                "Diagnosis",
                "label"
            ]
        ]
    )

    test_subject_labels = (
        fold_info[
            fold_info[fold_column]
            == "Test"
        ]
        [
            [
                "SubjectID",
                "Diagnosis",
                "label"
            ]
        ]
    )

    train_subject_labels.to_csv(
        fold_root
        / "train_subjects.csv",
        index=False
    )

    test_subject_labels.to_csv(
        fold_root
        / "test_subjects.csv",
        index=False
    )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print("\n" + "=" * 80)

    print(
        f"FOLD {fold}"
    )

    print("=" * 80)

    print(
        "Train subjects:",
        len(train_subjects)
    )

    print(
        "Test subjects :",
        len(test_subjects)
    )

    print(
        "Train LungBeats:",
        len(train_df)
    )

    print(
        "Test LungBeats :",
        len(test_df)
    )

    print(
        "\nTrain diagnosis:"
    )

    print(
        train_subject_labels[
            "Diagnosis"
        ].value_counts()
        .to_string()
    )

    print(
        "\nTest diagnosis:"
    )

    print(
        test_subject_labels[
            "Diagnosis"
        ].value_counts()
        .to_string()
    )

    print(
        "\nTrain subjects:"
    )

    print(
        sorted(
            train_subjects
        )
    )

    print(
        "\nTest subjects:"
    )

    print(
        sorted(
            test_subjects
        )
    )


# ============================================================
# FINAL GLOBAL CHECK
# ============================================================

print("\n")
print("=" * 80)
print("FINAL BRACETS FOLD VERIFICATION")
print("=" * 80)

for fold in range(1, 6):

    fold_root = (
        DATASET_ROOT
        / f"fold_{fold}"
    )

    train_df = pd.read_csv(
        fold_root
        / "train"
        / "train_logmel_manifest.csv"
    )

    test_df = pd.read_csv(
        fold_root
        / "test"
        / "test_logmel_manifest.csv"
    )

    train_subjects = set(
        train_df[
            "subject_id"
        ]
        .astype(str)
        .str.zfill(2)
    )

    test_subjects = set(
        test_df[
            "subject_id"
        ]
        .astype(str)
        .str.zfill(2)
    )

    overlap = (
        train_subjects
        & test_subjects
    )

    if overlap:

        raise RuntimeError(
            f"Fold {fold} leakage: "
            f"{overlap}"
        )

    print(
        f"Fold {fold}: "
        f"PASS — "
        f"{len(train_subjects)} train subjects, "
        f"{len(test_subjects)} test subjects, "
        f"0 overlap"
    )


print("\n")
print("=" * 80)
print("ALL 5 FOLDS CREATED SUCCESSFULLY")
print("=" * 80)

print(
    "\nDataset:",
    DATASET_ROOT
)