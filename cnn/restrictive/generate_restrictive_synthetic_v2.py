from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# RESTRICTIVE LUNG FIBROSIS
# SYNTHETIC V2
# TRAINING-ONLY LOG-MEL AUGMENTATION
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

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "restrictive"
    / "synthetic_v2_logmel_features"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

N_MELS = 64
TIME_BINS = 126

# Five augmented versions per REAL fibrosis LungBeat
AUGMENTATIONS_PER_FEATURE = 5

RANDOM_SEED = 20260817

rng = np.random.default_rng(
    RANDOM_SEED
)


# ============================================================
# AUGMENTATION PARAMETERS
# ============================================================

# Time masking
TIME_MASK_MAX = 10

# Frequency masking
FREQ_MASK_MAX = 6

# Mild additive noise in normalized Log-Mel domain
NOISE_STD_MIN = 0.005
NOISE_STD_MAX = 0.025

# Mild amplitude scaling
AMPLITUDE_MIN = 0.95
AMPLITUDE_MAX = 1.05

# Mild spectral tilt
SPECTRAL_TILT_MIN = -0.08
SPECTRAL_TILT_MAX = 0.08


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("RESTRICTIVE LUNG FIBROSIS")
print("SYNTHETIC V2 TRAINING-ONLY AUGMENTATION")
print("=" * 80)

print(
    "\nFeature root:"
)

print(
    FEATURE_ROOT
)

print(
    "\nSynthetic V2 root:"
)

print(
    OUTPUT_ROOT
)

print(
    "\nAugmentations per real Fibrosis LungBeat:",
    AUGMENTATIONS_PER_FEATURE
)

print(
    "\nIMPORTANT:"
)

print(
    "ONLY TRAINING Fibrosis features will be augmented."
)

print(
    "Validation features will NOT be augmented."
)

print(
    "Test features will NOT be augmented."
)

print(
    "No synthetic subjects are created."
)

print(
    "All synthetic samples retain the original subject identity."
)


# ============================================================
# FEATURE LOADING
# ============================================================

def load_feature(
    path
):

    path = Path(
        path
    )

    if not path.is_absolute():

        path = (
            PROJECT_ROOT
            / path
        )

    if not path.exists():

        # Search by filename
        matches = list(
            FEATURE_ROOT.rglob(
                path.name
            )
        )

        if len(matches) == 0:

            raise FileNotFoundError(
                f"Feature not found:\n{path}"
            )

        path = matches[0]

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
            f"{feature.shape} in {path}"
        )

    feature = np.nan_to_num(
        feature,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return feature


# ============================================================
# SAVE FEATURE
# ============================================================

def save_feature(
    feature,
    path
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        path,
        feature.astype(
            np.float32
        )
    )


# ============================================================
# TIME MASKING
# ============================================================

def time_mask(
    feature
):

    augmented = feature.copy()

    width = augmented.shape[1]

    maximum = min(
        TIME_MASK_MAX,
        width // 8
    )

    if maximum < 1:

        return augmented

    mask_width = int(
        rng.integers(
            1,
            maximum + 1
        )
    )

    start_max = (
        width
        -
        mask_width
    )

    start = int(
        rng.integers(
            0,
            start_max + 1
        )
    )

    # Replace with local mean rather than zero.
    # This avoids creating an artificial silence pattern.
    replacement = float(
        np.mean(
            augmented
        )
    )

    augmented[
        :,
        start:start + mask_width
    ] = replacement

    return augmented


# ============================================================
# FREQUENCY MASKING
# ============================================================

def frequency_mask(
    feature
):

    augmented = feature.copy()

    height = augmented.shape[0]

    maximum = min(
        FREQ_MASK_MAX,
        height // 8
    )

    if maximum < 1:

        return augmented

    mask_height = int(
        rng.integers(
            1,
            maximum + 1
        )
    )

    start_max = (
        height
        -
        mask_height
    )

    start = int(
        rng.integers(
            0,
            start_max + 1
        )
    )

    replacement = float(
        np.mean(
            augmented
        )
    )

    augmented[
        start:start + mask_height,
        :
    ] = replacement

    return augmented


# ============================================================
# TIME + FREQUENCY MASKING
# ============================================================

def time_frequency_mask(
    feature
):

    augmented = time_mask(
        feature
    )

    augmented = frequency_mask(
        augmented
    )

    return augmented


# ============================================================
# MILD NOISE
# ============================================================

def mild_noise(
    feature
):

    augmented = feature.copy()

    std = float(
        rng.uniform(
            NOISE_STD_MIN,
            NOISE_STD_MAX
        )
    )

    noise = rng.normal(
        0.0,
        std,
        size=augmented.shape
    ).astype(
        np.float32
    )

    augmented += noise

    return augmented


# ============================================================
# AMPLITUDE PERTURBATION
# ============================================================

def amplitude_perturbation(
    feature
):

    augmented = feature.copy()

    scale = float(
        rng.uniform(
            AMPLITUDE_MIN,
            AMPLITUDE_MAX
        )
    )

    mean_value = np.mean(
        augmented
    )

    augmented = (
        mean_value
        +
        (
            augmented
            -
            mean_value
        )
        *
        scale
    )

    return augmented


# ============================================================
# SPECTRAL TILT
# ============================================================

def spectral_tilt(
    feature
):

    augmented = feature.copy()

    tilt = float(
        rng.uniform(
            SPECTRAL_TILT_MIN,
            SPECTRAL_TILT_MAX
        )
    )

    frequency_axis = np.linspace(
        -1.0,
        1.0,
        N_MELS,
        dtype=np.float32
    )

    scale = (
        1.0
        +
        tilt
        *
        frequency_axis
    )

    augmented = (
        augmented
        *
        scale[:, None]
    )

    return augmented


# ============================================================
# FIVE V2 AUGMENTATION TYPES
# ============================================================

def create_v2_augmentation(
    feature,
    augmentation_number
):

    if augmentation_number == 1:

        # Time masking
        return time_mask(
            feature
        )

    elif augmentation_number == 2:

        # Frequency masking
        return frequency_mask(
            feature
        )

    elif augmentation_number == 3:

        # Combined time + frequency masking
        return time_frequency_mask(
            feature
        )

    elif augmentation_number == 4:

        # Mild additive noise
        return mild_noise(
            feature
        )

    elif augmentation_number == 5:

        # Mild spectral + amplitude perturbation
        augmented = amplitude_perturbation(
            feature
        )

        augmented = spectral_tilt(
            augmented
        )

        return augmented

    else:

        raise ValueError(
            "Invalid augmentation number."
        )


# ============================================================
# FIND TRAINING MANIFEST
# ============================================================

def get_training_manifest(
    fold
):

    manifest = (
        FEATURE_ROOT
        / f"fold_{fold}"
        / "train"
        / "train_logmel_manifest.csv"
    )

    if not manifest.exists():

        raise FileNotFoundError(
            f"\nTraining manifest not found:\n"
            f"{manifest}"
        )

    return manifest


# ============================================================
# MAIN
# ============================================================

all_manifests = []

total_real = 0
total_synthetic = 0
total_failures = 0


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

    manifest_path = get_training_manifest(
        fold
    )

    manifest = pd.read_csv(
        manifest_path
    )

    # --------------------------------------------------------
    # ONLY FIBROSIS
    # --------------------------------------------------------

    fibrosis = manifest[
        manifest[
            "target"
        ].astype(str)
        == "Fibrosis"
    ].copy()

    print(
        "\nTraining Fibrosis LungBeats:"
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

    fold_output = (
        OUTPUT_ROOT
        / f"fold_{fold}"
        / "train"
    )

    fold_output.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    failures = 0

    # --------------------------------------------------------
    # GENERATE V2
    # --------------------------------------------------------

    for row_index, row in fibrosis.iterrows():

        source_path = row[
            "feature_path"
        ]

        try:

            feature = load_feature(
                source_path
            )

            for augmentation_number in range(
                1,
                AUGMENTATIONS_PER_FEATURE + 1
            ):

                synthetic = create_v2_augmentation(
                    feature,
                    augmentation_number
                )

                # ------------------------------------------------
                # Safety check
                # ------------------------------------------------

                if synthetic.shape != (
                    N_MELS,
                    TIME_BINS
                ):

                    raise ValueError(
                        "Augmented feature shape changed."
                    )

                if not np.isfinite(
                    synthetic
                ).all():

                    raise ValueError(
                        "Synthetic feature contains NaN/Inf."
                    )

                # ------------------------------------------------
                # Filename
                # ------------------------------------------------

                subject_id = str(
                    row[
                        "subject_id"
                    ]
                )

                recording_id = str(
                    row[
                        "recording_id"
                    ]
                )

                lungbeat_index = int(
                    row[
                        "lungbeat_index"
                    ]
                )

                filename = (
                    f"V2_"
                    f"F{fold}_"
                    f"S{subject_id}_"
                    f"{recording_id}_"
                    f"LB{lungbeat_index}_"
                    f"AUG{augmentation_number}.npy"
                )

                output_path = (
                    fold_output
                    / filename
                )

                save_feature(
                    synthetic,
                    output_path
                )

                # ------------------------------------------------
                # Manifest row
                # ------------------------------------------------

                rows.append(
                    {
                        "fold":
                            fold,

                        "split":
                            "train",

                        "source_type":
                            "synthetic_v2",

                        "target":
                            "Fibrosis",

                        "label":
                            1,

                        "subject_id":
                            subject_id,

                        "recording_id":
                            recording_id,

                        "lungbeat_index":
                            lungbeat_index,

                        "augmentation_type":
                            augmentation_number,

                        "source_feature_path":
                            str(
                                source_path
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

        except Exception as error:

            failures += 1

            print(
                "\nERROR:"
            )

            print(
                f"Subject: "
                f"{row['subject_id']}"
            )

            print(
                f"Recording: "
                f"{row['recording_id']}"
            )

            print(
                f"Error: "
                f"{error}"
            )

    # --------------------------------------------------------
    # Fold manifest
    # --------------------------------------------------------

    fold_manifest = pd.DataFrame(
        rows
    )

    manifest_output = (
        fold_output
        / "synthetic_v2_fibrosis_logmel_manifest.csv"
    )

    fold_manifest.to_csv(
        manifest_output,
        index=False
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    real_count = len(
        fibrosis
    )

    synthetic_count = len(
        fold_manifest
    )

    expected_count = (
        real_count
        *
        AUGMENTATIONS_PER_FEATURE
    )

    total_real += real_count

    total_synthetic += synthetic_count

    total_failures += failures

    print("\n")
    print(
        "-" * 80
    )

    print(
        f"FOLD {fold} SYNTHETIC V2 SUMMARY"
    )

    print(
        "-" * 80
    )

    print(
        "Real Fibrosis LungBeats :",
        real_count
    )

    print(
        "Synthetic V2 features   :",
        synthetic_count
    )

    print(
        "Expected synthetic      :",
        expected_count
    )

    print(
        "Failures                :",
        failures
    )

    print(
        "\nFeature shapes:"
    )

    if not fold_manifest.empty:

        print(
            fold_manifest[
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

    print(
        "\nManifest:"
    )

    print(
        manifest_output
    )

    all_manifests.append(
        fold_manifest
    )


# ============================================================
# COMBINED MANIFEST
# ============================================================

if all_manifests:

    combined = pd.concat(
        all_manifests,
        ignore_index=True
    )

else:

    combined = pd.DataFrame()


combined_manifest_path = (
    OUTPUT_ROOT
    / "restrictive_all_synthetic_v2_fibrosis_manifest.csv"
)

combined.to_csv(
    combined_manifest_path,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("SYNTHETIC V2 GENERATION COMPLETED")
print("=" * 80)

print(
    "\nTotal real Fibrosis LungBeats processed:"
)

print(
    total_real
)

print(
    "\nTotal synthetic V2 features:"
)

print(
    total_synthetic
)

print(
    "\nExpected synthetic features:"
)

print(
    total_real
    *
    AUGMENTATIONS_PER_FEATURE
)

print(
    "\nTotal failures:"
)

print(
    total_failures
)

print(
    "\nSynthetic features by fold:"
)

if not combined.empty:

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

if not combined.empty:

    print(
        combined[
            "subject_id"
        ]
        .astype(str)
        .value_counts()
        .sort_index()
        .to_string()
    )

print(
    "\nAugmentation distribution:"
)

if not combined.empty:

    print(
        combined[
            "augmentation_type"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

print(
    "\nFeature shapes:"
)

if not combined.empty:

    print(
        combined[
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

print(
    "\nCombined manifest:"
)

print(
    combined_manifest_path
)


# ============================================================
# LEAKAGE CHECK
# ============================================================

print("\n")
print("=" * 80)
print("LEAKAGE SAFETY CHECK")
print("=" * 80)

print(
    "\nSynthetic V2 generated ONLY from training manifests."
)

print(
    "Validation features were NOT augmented."
)

print(
    "Test features were NOT augmented."
)

print(
    "No synthetic subjects were created."
)

print(
    "Synthetic features retain the source subject identity."
)

print(
    "Therefore synthetic features MUST remain inside "
    "their corresponding training fold."
)


# ============================================================
# FINAL VALIDATION
# ============================================================

expected_total = (
    total_real
    *
    AUGMENTATIONS_PER_FEATURE
)

if total_synthetic != expected_total:

    raise RuntimeError(
        "\nSynthetic count mismatch!"
        f"\nExpected: {expected_total}"
        f"\nCreated: {total_synthetic}"
    )

if total_failures != 0:

    raise RuntimeError(
        f"\nGeneration completed with "
        f"{total_failures} failures."
    )

print("\n")
print("=" * 80)
print("FINAL VALIDATION PASSED")
print("=" * 80)

print(
    "\nAll expected Synthetic V2 features were created."
)

print(
    "\nDO NOT TRAIN THE MODEL YET."
)

print(
    "Paste the complete output here for verification."
)

print(
    "\nNext step will be a separate V2 training experiment."
)