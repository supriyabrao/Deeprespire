from pathlib import Path
import random
import numpy as np
import pandas as pd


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

SEED = 42

AUGMENTATIONS_PER_REAL = 3

N_MELS = 64
TIME_BINS = 126


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("RESTRICTIVE LUNG FIBROSIS")
print("TRAINING-ONLY SYNTHETIC LOG-MEL AUGMENTATION")
print("=" * 80)

print("\nFeature root:")
print(FEATURE_ROOT)

print("\nSynthetic root:")
print(SYNTHETIC_ROOT)

print("\nAugmentations per real Fibrosis LungBeat:")
print(AUGMENTATIONS_PER_REAL)

print("\nIMPORTANT:")
print("Only TRAINING Fibrosis features will be augmented.")
print("Validation and TEST features will NOT be augmented.")
print("No new synthetic subjects are being created.")


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

SYNTHETIC_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# AUGMENTATION FUNCTIONS
# ============================================================

def time_mask(
    feature,
    max_width=12
):

    augmented = feature.copy()

    width = random.randint(
        2,
        max_width
    )

    start = random.randint(
        0,
        max(
            0,
            TIME_BINS - width
        )
    )

    # Use the local mean instead of zero so that
    # the augmentation does not create an artificial
    # zero-energy region.
    replacement = np.mean(
        augmented,
        axis=1,
        keepdims=True
    )

    augmented[
        :,
        start:start + width
    ] = replacement

    return augmented


def frequency_mask(
    feature,
    max_width=8
):

    augmented = feature.copy()

    width = random.randint(
        1,
        max_width
    )

    start = random.randint(
        0,
        max(
            0,
            N_MELS - width
        )
    )

    replacement = np.mean(
        augmented,
        axis=0,
        keepdims=True
    )

    augmented[
        start:start + width,
        :
    ] = replacement

    return augmented


def gain_perturbation(
    feature
):

    augmented = feature.copy()

    gain = random.uniform(
        0.95,
        1.05
    )

    mean = np.mean(
        augmented
    )

    augmented = (
        mean
        + gain
        * (
            augmented
            - mean
        )
    )

    return augmented


def gaussian_noise(
    feature
):

    augmented = feature.copy()

    feature_std = np.std(
        augmented
    )

    noise_std = (
        feature_std
        * random.uniform(
            0.005,
            0.02
        )
    )

    noise = np.random.normal(
        0.0,
        noise_std,
        size=augmented.shape
    )

    augmented = (
        augmented
        + noise
    )

    return augmented


def augment_fibrosis_feature(
    feature
):

    augmented = feature.copy()

    # --------------------------------------------------------
    # Apply a small random combination of transformations.
    # We deliberately do NOT apply aggressive transformations.
    # --------------------------------------------------------

    transformations = [
        time_mask,
        frequency_mask,
        gain_perturbation,
        gaussian_noise
    ]

    selected = random.sample(
        transformations,
        k=random.randint(
            1,
            3
        )
    )

    for transform in selected:

        augmented = transform(
            augmented
        )

    augmented = np.nan_to_num(
        augmented,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return augmented.astype(
        np.float32
    )


# ============================================================
# FIND FEATURE PATH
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

    ]

    for candidate in candidates:

        if candidate.exists():

            return candidate

    # Search by filename as a final fallback.
    matches = list(
        FEATURE_ROOT.rglob(
            path.name
        )
    )

    if matches:

        return matches[0]

    raise FileNotFoundError(
        f"Could not locate feature:\n{path}"
    )


# ============================================================
# PROCESS ONE FOLD
# ============================================================

def process_fold(
    fold
):

    print("\n")
    print("=" * 80)
    print(
        f"FOLD {fold}"
    )
    print("=" * 80)

    manifest_path = (
        FEATURE_ROOT
        / f"fold_{fold}"
        / "train"
        / "train_logmel_manifest.csv"
    )

    if not manifest_path.exists():

        raise FileNotFoundError(
            f"Training manifest not found:\n"
            f"{manifest_path}"
        )

    manifest = pd.read_csv(
        manifest_path
    )

    # --------------------------------------------------------
    # Confirm this is TRAIN only
    # --------------------------------------------------------

    if "split" in manifest.columns:

        unexpected = (
            manifest[
                "split"
            ]
            .astype(str)
            .str.lower()
            .ne("train")
        )

        if unexpected.any():

            raise RuntimeError(
                f"Non-training samples found in "
                f"Fold {fold} training manifest."
            )

    # --------------------------------------------------------
    # Only Fibrosis
    # --------------------------------------------------------

    fibrosis = manifest[
        manifest[
            "target"
        ].astype(str).str.lower()
        == "fibrosis"
    ].copy()

    if fibrosis.empty:

        raise ValueError(
            f"No Fibrosis training features "
            f"found in Fold {fold}."
        )

    print(
        "\nReal Fibrosis LungBeats:"
    )

    print(
        len(fibrosis)
    )

    print(
        "\nFibrosis subjects:"
    )

    print(
        sorted(
            fibrosis[
                "subject_id"
            ]
            .astype(str)
            .unique()
        )
    )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    output_dir = (
        SYNTHETIC_ROOT
        / f"fold_{fold}"
        / "train"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    synthetic_rows = []

    successful = 0
    failed = 0

    # ========================================================
    # GENERATE AUGMENTED FEATURES
    # ========================================================

    for row_index, row in fibrosis.iterrows():

        try:

            original_path = (
                resolve_feature_path(
                    row[
                        "feature_path"
                    ]
                )
            )

            feature = np.load(
                original_path
            ).astype(
                np.float32
            )

            if feature.shape != (
                N_MELS,
                TIME_BINS
            ):

                raise ValueError(
                    f"Unexpected shape "
                    f"{feature.shape}"
                )

            # ------------------------------------------------
            # Generate controlled variants
            # ------------------------------------------------

            for aug_index in range(
                1,
                AUGMENTATIONS_PER_REAL + 1
            ):

                synthetic_feature = (
                    augment_fibrosis_feature(
                        feature
                    )
                )

                # ------------------------------------------------
                # Unique output filename
                # ------------------------------------------------

                original_stem = (
                    original_path.stem
                )

                output_filename = (
                    f"{original_stem}"
                    f"_synthetic_{aug_index:02d}.npy"
                )

                output_path = (
                    output_dir
                    / output_filename
                )

                np.save(
                    output_path,
                    synthetic_feature
                )

                # ------------------------------------------------
                # Manifest row
                # ------------------------------------------------

                synthetic_rows.append(
                    {
                        "fold":
                            fold,

                        "split":
                            "train",

                        "subject_id":
                            str(
                                row[
                                    "subject_id"
                                ]
                            ),

                        "recording_id":
                            str(
                                row[
                                    "recording_id"
                                ]
                            ),

                        "target":
                            "Fibrosis",

                        "label":
                            1,

                        "lungbeat_index":
                            int(
                                row[
                                    "lungbeat_index"
                                ]
                            ),

                        "synthetic":
                            1,

                        "augmentation_index":
                            aug_index,

                        "source_feature_path":
                            str(
                                original_path
                            ),

                        "feature_path":
                            str(
                                output_path
                            ),

                        "feature_height":
                            N_MELS,

                        "feature_width":
                            TIME_BINS
                    }
                )

                successful += 1

        except Exception as error:

            failed += 1

            print(
                "\nERROR:"
            )

            print(
                "Row:",
                row_index
            )

            print(
                "Recording:",
                row.get(
                    "recording_id",
                    "unknown"
                )
            )

            print(
                "Error:",
                error
            )

    # ========================================================
    # SAVE MANIFEST
    # ========================================================

    synthetic_df = pd.DataFrame(
        synthetic_rows
    )

    manifest_output = (
        output_dir
        / "synthetic_fibrosis_logmel_manifest.csv"
    )

    synthetic_df.to_csv(
        manifest_output,
        index=False
    )

    # ========================================================
    # VERIFICATION
    # ========================================================

    print("\n")
    print("-" * 80)
    print(
        f"FOLD {fold} SYNTHETIC DATA SUMMARY"
    )
    print("-" * 80)

    print(
        "Real Fibrosis LungBeats :",
        len(fibrosis)
    )

    print(
        "Synthetic features      :",
        len(synthetic_df)
    )

    print(
        "Expected synthetic      :",
        len(fibrosis)
        * AUGMENTATIONS_PER_REAL
    )

    print(
        "Failures                :",
        failed
    )

    if not synthetic_df.empty:

        print(
            "\nSynthetic subjects:"
        )

        print(
            sorted(
                synthetic_df[
                    "subject_id"
                ]
                .unique()
            )
        )

        print(
            "\nFeature shapes:"
        )

        print(
            synthetic_df[
                [
                    "feature_height",
                    "feature_width"
                ]
            ]
            .drop_duplicates()
            .to_string(
                index=False
            )
        )

    if (
        len(synthetic_df)
        !=
        len(fibrosis)
        * AUGMENTATIONS_PER_REAL
    ):

        raise RuntimeError(
            f"Fold {fold}: unexpected number "
            "of synthetic features."
        )

    if failed != 0:

        raise RuntimeError(
            f"Fold {fold}: augmentation failures "
            "were detected."
        )

    print(
        "\nManifest:"
    )

    print(
        manifest_output
    )

    return synthetic_df


# ============================================================
# RUN ALL FOLDS
# ============================================================

all_synthetic = []

for fold in range(
    1,
    5
):

    fold_df = process_fold(
        fold
    )

    all_synthetic.append(
        fold_df
    )


# ============================================================
# COMBINE MANIFESTS
# ============================================================

combined = pd.concat(
    all_synthetic,
    ignore_index=True
)

combined_manifest = (
    SYNTHETIC_ROOT
    / "restrictive_all_synthetic_fibrosis_manifest.csv"
)

combined.to_csv(
    combined_manifest,
    index=False
)


# ============================================================
# FINAL VERIFICATION
# ============================================================

print("\n")
print("=" * 80)
print("SYNTHETIC FIBROSIS GENERATION COMPLETED")
print("=" * 80)

print(
    "\nTotal synthetic features:"
)

print(
    len(combined)
)

print(
    "\nSynthetic features by fold:"
)

print(
    combined[
        "fold"
    ]
    .value_counts()
    .sort_index()
    .to_string()
)

print(
    "\nSynthetic features by subject:"
)

print(
    combined[
        "subject_id"
    ]
    .value_counts()
    .sort_index()
    .to_string()
)

print(
    "\nTarget:"
)

print(
    combined[
        "target"
    ]
    .value_counts()
    .to_string()
)

print(
    "\nCombined manifest:"
)

print(
    combined_manifest
)

print("\n")
print("=" * 80)
print("LEAKAGE SAFETY CHECK")
print("=" * 80)

print(
    "Synthetic data was generated ONLY from "
    "training manifests."
)

print(
    "Validation data was NOT augmented."
)

print(
    "Test data was NOT augmented."
)

print(
    "No synthetic subjects were created."
)

print(
    "Synthetic samples retain the identity of "
    "their real training subject."
)

print(
    "Therefore synthetic samples MUST remain "
    "inside that subject's training fold."
)

print("\n")
print("=" * 80)
print("NEXT STEP")
print("=" * 80)

print(
    "Do NOT train the model yet."
)

print(
    "First verify the synthetic counts above."
)