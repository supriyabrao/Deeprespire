from pathlib import Path
import numpy as np
import pandas as pd
import librosa


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

LUNGBEAT_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "restrictive"
    / "lungbeats"
)

FEATURE_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "restrictive"
    / "logmel_features"
)

SAMPLE_RATE = 4000

# ------------------------------------------------------------
# Log-Mel parameters
# ------------------------------------------------------------

N_FFT = 256
HOP_LENGTH = 64
N_MELS = 64

FMIN = 50
FMAX = 1800

POWER = 2.0


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("RESTRICTIVE LUNGBEAT LOG-MEL FEATURE EXTRACTION")
print("=" * 80)

print("\nProject Root:")
print(PROJECT_ROOT)

print("\nLungBeat Root:")
print(LUNGBEAT_ROOT)

print("\nFeature Root:")
print(FEATURE_ROOT)

print("\nConfiguration:")
print("Sample rate :", SAMPLE_RATE)
print("N_FFT       :", N_FFT)
print("Hop length  :", HOP_LENGTH)
print("N_MELS      :", N_MELS)
print("FMIN        :", FMIN)
print("FMAX        :", FMAX)
print("Power       :", POWER)


# ============================================================
# VALIDATION
# ============================================================

if not LUNGBEAT_ROOT.exists():

    raise FileNotFoundError(
        f"LungBeat directory not found:\n"
        f"{LUNGBEAT_ROOT}"
    )


# ============================================================
# CREATE FEATURE ROOT
# ============================================================

FEATURE_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD AUDIO
# ============================================================

def load_lungbeat(
    audio_path
):

    signal, sr = librosa.load(
        str(audio_path),
        sr=SAMPLE_RATE,
        mono=True
    )

    signal = np.asarray(
        signal,
        dtype=np.float32
    )

    signal = np.nan_to_num(
        signal,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return signal, sr


# ============================================================
# LOG-MEL EXTRACTION
# ============================================================

def extract_logmel(
    signal
):

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=POWER
    )

    logmel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    return logmel.astype(
        np.float32
    )


# ============================================================
# PROCESS ONE SPLIT
# ============================================================

def process_split(
    fold,
    split
):

    print("\n")
    print("=" * 80)

    print(
        f"FOLD {fold} | {split.upper()}"
    )

    print("=" * 80)

    manifest_path = (
        LUNGBEAT_ROOT
        / f"fold_{fold}"
        / split
        / f"{split}_lungbeat_manifest.csv"
    )

    if not manifest_path.exists():

        raise FileNotFoundError(
            f"Manifest not found:\n"
            f"{manifest_path}"
        )

    manifest = pd.read_csv(
        manifest_path
    )

    print(
        "\nManifest:"
    )

    print(
        manifest_path
    )

    print(
        "\nLungBeats:",
        len(manifest)
    )

    required = [
        "fold",
        "split",
        "subject_id",
        "recording_id",
        "target",
        "lungbeat_index",
        "lungbeat_path"
    ]

    missing = [
        column
        for column in required
        if column not in manifest.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    output_dir = (
        FEATURE_ROOT
        / f"fold_{fold}"
        / split
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    failures = []

    processed = 0

    # ========================================================
    # PROCESS LUNGBEATS
    # ========================================================

    for number, row in enumerate(
        manifest.itertuples(
            index=False
        ),
        start=1
    ):

        lungbeat_path = Path(
            row.lungbeat_path
        )

        print(
            f"[{number:04d}/"
            f"{len(manifest):04d}] "
            f"{row.recording_id} | "
            f"LungBeat "
            f"{row.lungbeat_index}"
        )

        if not lungbeat_path.exists():

            failures.append(
                {
                    "fold": fold,
                    "split": split,
                    "subject_id":
                        str(row.subject_id),
                    "recording_id":
                        str(row.recording_id),
                    "lungbeat_index":
                        int(row.lungbeat_index),
                    "reason":
                        "LungBeat file not found",
                    "lungbeat_path":
                        str(lungbeat_path)
                }
            )

            continue

        try:

            signal, sr = load_lungbeat(
                lungbeat_path
            )

            # ------------------------------------------------
            # Verify duration
            # ------------------------------------------------

            expected_samples = (
                SAMPLE_RATE * 2
            )

            if len(signal) != expected_samples:

                failures.append(
                    {
                        "fold": fold,
                        "split": split,
                        "subject_id":
                            str(row.subject_id),
                        "recording_id":
                            str(row.recording_id),
                        "lungbeat_index":
                            int(row.lungbeat_index),
                        "reason":
                            (
                                "Unexpected sample count: "
                                f"{len(signal)}"
                            ),
                        "lungbeat_path":
                            str(lungbeat_path)
                    }
                )

                continue

            # ------------------------------------------------
            # Extract Log-Mel
            # ------------------------------------------------

            logmel = extract_logmel(
                signal
            )

            # ------------------------------------------------
            # Feature filename
            # ------------------------------------------------

            feature_filename = (
                f"{row.recording_id}_"
                f"lb_{int(row.lungbeat_index):04d}.npy"
            )

            feature_path = (
                output_dir
                / str(row.subject_id)
                / str(row.recording_id)
                / feature_filename
            )

            feature_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            np.save(
                feature_path,
                logmel
            )

            rows.append(
                {
                    "fold":
                        int(row.fold),

                    "split":
                        str(row.split),

                    "subject_id":
                        str(row.subject_id),

                    "recording_id":
                        str(row.recording_id),

                    "recording_prefix":
                        getattr(
                            row,
                            "recording_prefix",
                            ""
                        ),

                    "target":
                        str(row.target),

                    "lungbeat_index":
                        int(
                            row.lungbeat_index
                        ),

                    "start_sec":
                        float(
                            row.start_sec
                        ),

                    "end_sec":
                        float(
                            row.end_sec
                        ),

                    "duration_sec":
                        float(
                            row.duration_sec
                        ),

                    "sample_rate":
                        SAMPLE_RATE,

                    "n_fft":
                        N_FFT,

                    "hop_length":
                        HOP_LENGTH,

                    "n_mels":
                        N_MELS,

                    "fmin":
                        FMIN,

                    "fmax":
                        FMAX,

                    "feature_height":
                        int(
                            logmel.shape[0]
                        ),

                    "feature_width":
                        int(
                            logmel.shape[1]
                        ),

                    "lungbeat_path":
                        str(
                            lungbeat_path
                        ),

                    "feature_path":
                        str(
                            feature_path
                        )
                }
            )

            processed += 1

        except Exception as e:

            failures.append(
                {
                    "fold": fold,
                    "split": split,
                    "subject_id":
                        str(row.subject_id),
                    "recording_id":
                        str(row.recording_id),
                    "lungbeat_index":
                        int(row.lungbeat_index),
                    "reason":
                        str(e),
                    "lungbeat_path":
                        str(lungbeat_path)
                }
            )

    # ========================================================
    # SAVE MANIFEST
    # ========================================================

    feature_df = pd.DataFrame(
        rows
    )

    output_manifest = (
        output_dir
        / f"{split}_logmel_manifest.csv"
    )

    feature_df.to_csv(
        output_manifest,
        index=False
    )

    # ========================================================
    # SAVE FAILURES
    # ========================================================

    failure_manifest = (
        output_dir
        / f"{split}_logmel_failures.csv"
    )

    pd.DataFrame(
        failures
    ).to_csv(
        failure_manifest,
        index=False
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\nSplit summary:")

    print(
        "Input LungBeats :",
        len(manifest)
    )

    print(
        "Features created:",
        processed
    )

    print(
        "Failures        :",
        len(failures)
    )

    if not feature_df.empty:

        print(
            "\nFeature shape:"
        )

        print(
            feature_df[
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
            "\nTarget distribution:"
        )

        print(
            feature_df[
                "target"
            ]
            .value_counts()
            .to_string()
        )

    print(
        "\nFeature manifest:"
    )

    print(
        output_manifest
    )

    return feature_df


# ============================================================
# PROCESS ALL FOLDS
# ============================================================

all_features = []


for fold in range(1, 5):

    for split in [
        "train",
        "validation",
        "test"
    ]:

        result = process_split(
            fold,
            split
        )

        if not result.empty:

            all_features.append(
                result
            )


# ============================================================
# COMBINED MANIFEST
# ============================================================

if all_features:

    combined = pd.concat(
        all_features,
        ignore_index=True
    )

else:

    combined = pd.DataFrame()


combined_manifest = (
    FEATURE_ROOT
    / "restrictive_all_logmel_manifest.csv"
)

combined.to_csv(
    combined_manifest,
    index=False
)


# ============================================================
# GLOBAL SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("GLOBAL LOG-MEL SUMMARY")
print("=" * 80)

print(
    "\nTotal features:",
    len(combined)
)

if not combined.empty:

    print(
        "\nFeatures by fold/split:"
    )

    print(
        combined
        .groupby(
            ["fold", "split"]
        )
        .size()
        .to_string()
    )

    print(
        "\nFeatures by target:"
    )

    print(
        combined[
            "target"
        ]
        .value_counts()
        .to_string()
    )

    print(
        "\nFeature shapes:"
    )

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


# ============================================================
# FINAL VALIDATION
# ============================================================

if not combined.empty:

    shapes = (
        combined[
            [
                "feature_height",
                "feature_width"
            ]
        ]
        .drop_duplicates()
    )

    if len(shapes) != 1:

        raise RuntimeError(
            "Feature dimensions are inconsistent."
        )

    expected_height = N_MELS

    if (
        shapes.iloc[0][
            "feature_height"
        ]
        != expected_height
    ):

        raise RuntimeError(
            "Unexpected Log-Mel height."
        )


print("\n")
print("=" * 80)
print("LOG-MEL EXTRACTION COMPLETED")
print("=" * 80)

print(
    "\nFeature directory:"
)

print(
    FEATURE_ROOT
)

print(
    "\nCombined manifest:"
)

print(
    combined_manifest
)

print(
    "\nConfiguration:"
)

print(
    f"Mel bands       : {N_MELS}"
)

print(
    f"N_FFT           : {N_FFT}"
)

print(
    f"Hop length      : {HOP_LENGTH}"
)

print(
    f"Frequency range : {FMIN} - {FMAX} Hz"
)

print(
    "\nIMPORTANT:"
)

print(
    "No synthetic data has been generated."
)

print(
    "No augmentation has been applied."
)

print(
    "Validation and test features remain "
    "completely derived from original recordings."
)

print(
    "\nDo NOT train the model yet."
)

print(
    "Paste the complete output here for verification."
)