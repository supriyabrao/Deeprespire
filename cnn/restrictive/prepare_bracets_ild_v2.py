from pathlib import Path
import numpy as np
import pandas as pd
import librosa


# ============================================================
# BRACETS ILD V2 PREPROCESSING
# ============================================================
#
# ILD vs Healthy
#
# BRACETS WAV
#     ↓
# respiratory LungBeat segmentation
#     ↓
# Log-Mel
#     ↓
# 64 × 126
#     ↓
# subject-level manifest
#
# IMPORTANT:
# - No synthetic augmentation
# - No validation/test augmentation
# - No model training
# - Existing v1 features are NOT modified
# ============================================================


# ============================================================
# PATHS
# ============================================================

BRACETS_ROOT = Path(
    r"D:\restrictive\BRACETS\BRAC\BRACETS"
)

DATA_ROOT = (
    BRACETS_ROOT / "Data"
)

METADATA_ROOT = (
    BRACETS_ROOT / "Metadata"
)

METADATA_PATH = (
    METADATA_ROOT / "Metadata.txt"
)

SPLIT_PATH = (
    METADATA_ROOT / "Split_Task_A1_B1.txt"
)

PROJECT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "restrictive"
    / "bracets_ild_v2"
)

FEATURE_ROOT = (
    OUTPUT_ROOT
    / "logmel_features"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

FEATURE_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# AUDIO / FEATURE PARAMETERS
# ============================================================

TARGET_SR = 16000

N_MELS = 64

TIME_BINS = 126

N_FFT = 1024

HOP_LENGTH = 256

FMIN = 50

FMAX = 8000


# ============================================================
# LUNGBEAT PARAMETERS
# ============================================================
#
# We use overlapping respiratory acoustic windows.
#
# The window is deliberately shorter than the previous
# implementation so that one window captures a compact
# respiratory acoustic event.
#
# We will validate the resulting distribution before training.
# ============================================================

BEAT_DURATION = 1.5

BEAT_HOP = 0.75


# ============================================================
# CLASSES
# ============================================================

CLASS_MAP = {
    "Healthy": 0,
    "ILD": 1
}


# ============================================================
# CHECK PATHS
# ============================================================

print("=" * 80)
print("BRACETS ILD V2")
print("RESPIRATORY LUNGBEAT + LOG-MEL PREPROCESSING")
print("=" * 80)

print("\nBRACETS ROOT:")
print(BRACETS_ROOT)

print("\nDATA ROOT:")
print(DATA_ROOT)

print("\nMETADATA:")
print(METADATA_PATH)

print("\nSPLIT:")
print(SPLIT_PATH)

print("\nOUTPUT:")
print(OUTPUT_ROOT)


for path in [
    BRACETS_ROOT,
    DATA_ROOT,
    METADATA_PATH,
    SPLIT_PATH
]:

    if not path.exists():

        raise FileNotFoundError(
            f"\nRequired path not found:\n{path}"
        )


# ============================================================
# LOAD METADATA
# ============================================================

def load_metadata():

    df = pd.read_csv(
        METADATA_PATH
    )

    required = [
        "SubjectID",
        "Diagnosis"
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing metadata columns: {missing}"
        )

    df["SubjectID"] = (
        df["SubjectID"]
        .astype(str)
        .str.extract(
            r"(\d+)"
        )[0]
        .str.zfill(2)
    )

    df = df[
        df["Diagnosis"].isin(
            CLASS_MAP.keys()
        )
    ].copy()

    df["label"] = (
        df["Diagnosis"]
        .map(CLASS_MAP)
        .astype(int)
    )

    return df


# ============================================================
# LOAD OFFICIAL BRACETS SPLITS
# ============================================================

def load_splits():

    df = pd.read_csv(
        SPLIT_PATH
    )

    if "SubjectID" not in df.columns:

        raise ValueError(
            "SubjectID missing from split file."
        )

    df["SubjectID"] = (
        df["SubjectID"]
        .astype(str)
        .str.extract(
            r"(\d+)"
        )[0]
        .str.zfill(2)
    )

    expected = [
        "Fold1",
        "Fold2",
        "Fold3",
        "Fold4",
        "Fold5"
    ]

    missing = [
        c for c in expected
        if c not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing fold columns: {missing}"
        )

    return df


# ============================================================
# FIND WAV FILES
# ============================================================

def find_wav_files():

    return sorted(
        DATA_ROOT.rglob(
            "*.wav"
        )
    )


# ============================================================
# GET SUBJECT ID
# ============================================================

def get_subject_id(
    wav_path
):

    # Example:
    #
    # 02_01_PBL.wav
    #
    # Subject ID = 02

    parts = (
        wav_path.stem
        .split("_")
    )

    if len(parts) < 1:

        return None

    subject_id = parts[0]

    if not subject_id.isdigit():

        return None

    return subject_id.zfill(2)


# ============================================================
# LOAD AUDIO
# ============================================================

def load_audio(
    path
):

    audio, sr = librosa.load(
        path,
        sr=TARGET_SR,
        mono=True
    )

    audio = np.asarray(
        audio,
        dtype=np.float32
    )

    return audio, sr


# ============================================================
# AUDIO NORMALIZATION
# ============================================================

def normalize_audio(
    audio
):

    audio = (
        audio
        - np.mean(audio)
    )

    peak = np.max(
        np.abs(audio)
    )

    if peak > 0:

        audio = (
            audio / peak
        )

    return audio


# ============================================================
# REMOVE LONG SILENCE
# ============================================================

def trim_silence(
    audio,
    sr
):

    if len(audio) == 0:

        return audio

    trimmed, _ = (
        librosa.effects.trim(
            audio,
            top_db=35
        )
    )

    return trimmed


# ============================================================
# LUNGBEAT SEGMENTATION
# ============================================================

def segment_lungbeats(
    audio,
    sr
):

    beat_samples = int(
        BEAT_DURATION * sr
    )

    hop_samples = int(
        BEAT_HOP * sr
    )

    if len(audio) < beat_samples:

        return []

    beats = []

    start = 0

    while (
        start + beat_samples
        <= len(audio)
    ):

        beat = audio[
            start:
            start + beat_samples
        ]

        # ----------------------------------------------------
        # Basic quality checks
        # ----------------------------------------------------

        rms = np.sqrt(
            np.mean(
                beat ** 2
            )
        )

        std = np.std(
            beat
        )

        peak = np.max(
            np.abs(beat)
        )

        # Reject essentially silent windows.
        #
        # We intentionally do NOT apply aggressive
        # disease-dependent filtering.
        #

        if (
            rms > 1e-4
            and std > 1e-4
            and peak > 1e-4
        ):

            beats.append(
                beat.astype(
                    np.float32
                )
            )

        start += hop_samples

    return beats


# ============================================================
# LOG-MEL EXTRACTION
# ============================================================

def extract_logmel(
    beat,
    sr
):

    mel = librosa.feature.melspectrogram(
        y=beat,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=min(
            FMAX,
            sr // 2
        ),
        power=2.0
    )

    logmel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    # --------------------------------------------------------
    # Force exact 126 time bins
    # --------------------------------------------------------

    if logmel.shape[1] < TIME_BINS:

        pad_width = (
            TIME_BINS
            - logmel.shape[1]
        )

        logmel = np.pad(
            logmel,
            (
                (0, 0),
                (0, pad_width)
            ),
            mode="constant"
        )

    elif logmel.shape[1] > TIME_BINS:

        logmel = (
            logmel[
                :,
                :TIME_BINS
            ]
        )

    return np.asarray(
        logmel,
        dtype=np.float32
    )


# ============================================================
# MAIN
# ============================================================

def main():

    metadata = load_metadata()

    splits = load_splits()

    print("\n")
    print("=" * 80)
    print("SELECTED CLASSES")
    print("=" * 80)

    print(
        metadata[
            "Diagnosis"
        ].value_counts()
    )

    print("\nSelected subjects:")

    print(
        metadata[
            [
                "SubjectID",
                "Diagnosis"
            ]
        ]
        .sort_values(
            "SubjectID"
        )
        .to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Verify official split coverage
    # --------------------------------------------------------

    selected_subjects = set(
        metadata[
            "SubjectID"
        ]
    )

    split_subjects = set(
        splits[
            "SubjectID"
        ]
    )

    missing_split = (
        selected_subjects
        - split_subjects
    )

    if missing_split:

        raise RuntimeError(
            "Selected subjects missing "
            f"from official split: "
            f"{sorted(missing_split)}"
        )

    # --------------------------------------------------------
    # WAV discovery
    # --------------------------------------------------------

    wav_files = find_wav_files()

    print(
        "\nTotal WAV files found:",
        len(wav_files)
    )

    metadata_lookup = (
        metadata
        .set_index(
            "SubjectID"
        )
        .to_dict(
            "index"
        )
    )

    selected_wavs = []

    for wav_path in wav_files:

        subject_id = (
            get_subject_id(
                wav_path
            )
        )

        if (
            subject_id
            in selected_subjects
        ):

            selected_wavs.append(
                wav_path
            )

    print(
        "Selected WAV files:",
        len(selected_wavs)
    )

    # --------------------------------------------------------
    # Processing
    # --------------------------------------------------------

    rows = []

    processed = 0

    skipped = 0

    total_beats = 0

    recording_counts = {}

    beat_counts = {}

    for wav_path in selected_wavs:

        subject_id = (
            get_subject_id(
                wav_path
            )
        )

        info = (
            metadata_lookup[
                subject_id
            ]
        )

        diagnosis = (
            info["Diagnosis"]
        )

        label = int(
            info["label"]
        )

        recording_id = (
            wav_path.stem
        )

        try:

            audio, sr = (
                load_audio(
                    wav_path
                )
            )

            audio = (
                trim_silence(
                    audio,
                    sr
                )
            )

            audio = (
                normalize_audio(
                    audio
                )
            )

            beats = (
                segment_lungbeats(
                    audio,
                    sr
                )
            )

        except Exception as e:

            print(
                "\nFAILED:",
                wav_path
            )

            print(
                "Reason:",
                e
            )

            skipped += 1

            continue

        if not beats:

            skipped += 1

            continue

        feature_dir = (
            FEATURE_ROOT
            / subject_id
            / recording_id
        )

        feature_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        recording_counts[
            subject_id
        ] = (
            recording_counts.get(
                subject_id,
                0
            ) + 1
        )

        beat_counts[
            subject_id
        ] = (
            beat_counts.get(
                subject_id,
                0
            ) + len(beats)
        )

        for beat_index, beat in enumerate(
            beats
        ):

            logmel = (
                extract_logmel(
                    beat,
                    sr
                )
            )

            if logmel.shape != (
                N_MELS,
                TIME_BINS
            ):

                raise RuntimeError(
                    f"Invalid feature shape "
                    f"{logmel.shape} for "
                    f"{wav_path}"
                )

            feature_path = (
                feature_dir
                / (
                    f"{recording_id}"
                    f"_lb_{beat_index:04d}.npy"
                )
            )

            np.save(
                feature_path,
                logmel
            )

            rows.append(
                {
                    "subject_id":
                        subject_id,

                    "recording_id":
                        recording_id,

                    "diagnosis":
                        diagnosis,

                    "label":
                        label,

                    "lungbeat_index":
                        beat_index,

                    "source_wav":
                        str(
                            wav_path
                        ),

                    "feature_path":
                        str(
                            feature_path
                        ),

                    "sampling_rate":
                        sr,

                    "beat_duration":
                        BEAT_DURATION,

                    "beat_hop":
                        BEAT_HOP,

                    "feature_height":
                        N_MELS,

                    "feature_width":
                        TIME_BINS
                }
            )

            total_beats += 1

        processed += 1

        if (
            processed % 50
            == 0
        ):

            print(
                f"Processed: "
                f"{processed}/"
                f"{len(selected_wavs)}"
            )

    # --------------------------------------------------------
    # Manifest
    # --------------------------------------------------------

    manifest = pd.DataFrame(
        rows
    )

    manifest_path = (
        OUTPUT_ROOT
        / "bracets_ild_v2_logmel_manifest.csv"
    )

    manifest.to_csv(
        manifest_path,
        index=False
    )

    # --------------------------------------------------------
    # Save subject summary
    # --------------------------------------------------------

    subject_summary = []

    for subject_id in sorted(
        selected_subjects
    ):

        diagnosis = (
            metadata_lookup[
                subject_id
            ]["Diagnosis"]
        )

        subject_summary.append(
            {
                "subject_id":
                    subject_id,

                "diagnosis":
                    diagnosis,

                "label":
                    CLASS_MAP[
                        diagnosis
                    ],

                "recording_count":
                    recording_counts.get(
                        subject_id,
                        0
                    ),

                "lungbeat_count":
                    beat_counts.get(
                        subject_id,
                        0
                    )
            }
        )

    subject_summary_df = (
        pd.DataFrame(
            subject_summary
        )
    )

    subject_summary_path = (
        OUTPUT_ROOT
        / "bracets_ild_v2_subject_summary.csv"
    )

    subject_summary_df.to_csv(
        subject_summary_path,
        index=False
    )

    # --------------------------------------------------------
    # Save official fold information
    # --------------------------------------------------------

    fold_manifest = (
        metadata[
            [
                "SubjectID",
                "Diagnosis",
                "label"
            ]
        ]
        .merge(
            splits,
            on="SubjectID",
            how="left"
        )
    )

    fold_manifest_path = (
        OUTPUT_ROOT
        / "bracets_ild_v2_subject_folds.csv"
    )

    fold_manifest.to_csv(
        fold_manifest_path,
        index=False
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n")
    print("=" * 80)
    print("BRACETS ILD V2 PREPROCESSING COMPLETED")
    print("=" * 80)

    print(
        "\nSubjects:",
        len(
            selected_subjects
        )
    )

    print(
        "Selected WAV files:",
        len(selected_wavs)
    )

    print(
        "Processed WAV files:",
        processed
    )

    print(
        "Skipped WAV files:",
        skipped
    )

    print(
        "Total LungBeats:",
        total_beats
    )

    if not manifest.empty:

        print(
            "\nLungBeats by diagnosis:"
        )

        print(
            manifest[
                "diagnosis"
            ]
            .value_counts()
            .to_string()
        )

        print(
            "\nFeature shape:"
        )

        print(
            manifest[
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
        manifest_path
    )

    print(
        "\nSubject summary:"
    )

    print(
        subject_summary_path
    )

    print(
        "\nOfficial folds:"
    )

    print(
        fold_manifest_path
    )

    print("\n")


if __name__ == "__main__":

    main()