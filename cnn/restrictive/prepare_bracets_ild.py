from pathlib import Path
import numpy as np
import pandas as pd
import librosa


# ============================================================
# CONFIGURATION
# ============================================================

BRACETS_ROOT = Path(
    r"D:\restrictive\BRACETS\BRAC\BRACETS"
)

DATA_ROOT = (
    BRACETS_ROOT
    / "Data"
)

METADATA_ROOT = (
    BRACETS_ROOT
    / "Metadata"
)

PROJECT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "restrictive"
    / "bracets_ild"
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
# AUDIO PARAMETERS
# ============================================================

TARGET_SR = 16000

N_MELS = 64

TIME_BINS = 126

N_FFT = 1024

HOP_LENGTH = 256

FMIN = 50

FMAX = 8000


# ============================================================
# CLASS DEFINITIONS
# ============================================================

CLASS_MAP = {
    "Healthy": 0,
    "ILD": 1
}


# ============================================================
# METADATA FILES
# ============================================================

METADATA_PATH = (
    METADATA_ROOT
    / "Metadata.txt"
)

SPLIT_PATH = (
    METADATA_ROOT
    / "Split_Task_A1_B1.txt"
)


# ============================================================
# CHECK PATHS
# ============================================================

print("=" * 80)
print("BRACETS ILD / HEALTHY PREPROCESSING")
print("=" * 80)

print("\nBRACETS ROOT:")
print(BRACETS_ROOT)

print("\nDATA ROOT:")
print(DATA_ROOT)

print("\nMETADATA ROOT:")
print(METADATA_ROOT)

print("\nMetadata file:")
print(METADATA_PATH)

print("\nSplit file:")
print(SPLIT_PATH)


if not BRACETS_ROOT.exists():
    raise FileNotFoundError(
        f"BRACETS root not found:\n{BRACETS_ROOT}"
    )

if not DATA_ROOT.exists():
    raise FileNotFoundError(
        f"Data folder not found:\n{DATA_ROOT}"
    )

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"Metadata.txt not found:\n{METADATA_PATH}"
    )

if not SPLIT_PATH.exists():
    raise FileNotFoundError(
        f"Split file not found:\n{SPLIT_PATH}"
    )


# ============================================================
# LOAD METADATA
# ============================================================

def load_metadata():

    df = pd.read_csv(
        METADATA_PATH
    )

    print("\nMetadata columns:")
    print(
        df.columns.tolist()
    )

    # --------------------------------------------------------
    # Subject ID
    # --------------------------------------------------------

    df["SubjectID"] = (
        df["SubjectID"]
        .astype(str)
        .str.zfill(2)
    )

    # --------------------------------------------------------
    # Keep only ILD and Healthy
    # --------------------------------------------------------

    df = df[
        df["Diagnosis"].isin(
            CLASS_MAP.keys()
        )
    ].copy()

    df["label"] = (
        df["Diagnosis"]
        .map(CLASS_MAP)
    )

    return df


# ============================================================
# LOAD BRACETS SPLIT
# ============================================================

def load_split():

    split_df = pd.read_csv(
        SPLIT_PATH
    )

    split_df["SubjectID"] = (
        split_df["SubjectID"]
        .astype(str)
        .str.zfill(2)
    )

    return split_df


# ============================================================
# FIND WAV FILES
# ============================================================

def find_wav_files():

    wav_files = list(
        DATA_ROOT.rglob(
            "*.wav"
        )
    )

    return wav_files


# ============================================================
# SUBJECT ID
# ============================================================

def get_subject_id(
    wav_path
):

    # Example:
    #
    # 02_01_PBL.wav
    #
    # Subject = 02

    subject_id = (
        wav_path.stem
        .split("_")[0]
    )

    return (
        str(subject_id)
        .zfill(2)
    )


# ============================================================
# LOAD AUDIO
# ============================================================

def load_audio(
    path
):

    audio, sr = (
        librosa.load(
            path,
            sr=TARGET_SR,
            mono=True
        )
    )

    audio = (
        audio.astype(
            np.float32
        )
    )

    return (
        audio,
        TARGET_SR
    )


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_audio(
    audio
):

    audio = (
        audio
        - np.mean(audio)
    )

    max_abs = np.max(
        np.abs(audio)
    )

    if max_abs > 0:

        audio = (
            audio
            / max_abs
        )

    return audio


# ============================================================
# LUNGBEAT SEGMENTATION
# ============================================================

def segment_lungbeats(
    audio,
    sr
):

    # --------------------------------------------------------
    # Initial standardized window
    #
    # We will validate this before training.
    # --------------------------------------------------------

    beat_duration = 2.0

    hop_duration = 1.0

    beat_samples = int(
        beat_duration * sr
    )

    hop_samples = int(
        hop_duration * sr
    )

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

        # Remove essentially silent segments

        if np.std(
            beat
        ) > 1e-5:

            beats.append(
                beat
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

    mel = (
        librosa.feature.melspectrogram(
            y=beat,
            sr=sr,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            fmin=FMIN,
            fmax=FMAX
        )
    )

    logmel = (
        librosa.power_to_db(
            mel,
            ref=np.max
        )
    )

    # --------------------------------------------------------
    # Force 64 × 126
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

    return (
        logmel.astype(
            np.float32
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 80)
    print("LOADING METADATA")
    print("=" * 80)

    metadata = load_metadata()

    print("\nSelected diagnoses:")

    print(
        metadata[
            "Diagnosis"
        ]
        .value_counts()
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
    # Load split
    # --------------------------------------------------------

    split_df = load_split()

    print("\nSplit columns:")

    print(
        split_df.columns.tolist()
    )

    # --------------------------------------------------------
    # WAV files
    # --------------------------------------------------------

    wav_files = (
        find_wav_files()
    )

    print(
        "\nTotal WAV files found:",
        len(wav_files)
    )

    # --------------------------------------------------------
    # Process WAV files
    # --------------------------------------------------------

    rows = []

    processed_files = 0

    total_beats = 0

    skipped_files = 0

    selected_subjects = set(
        metadata[
            "SubjectID"
        ]
    )

    for wav_path in wav_files:

        subject_id = (
            get_subject_id(
                wav_path
            )
        )

        # ----------------------------------------------------
        # Only ILD and Healthy
        # ----------------------------------------------------

        if (
            subject_id
            not in selected_subjects
        ):

            continue

        subject_rows = metadata[
            metadata[
                "SubjectID"
            ]
            == subject_id
        ]

        if subject_rows.empty:

            continue

        metadata_row = (
            subject_rows.iloc[0]
        )

        diagnosis = (
            metadata_row[
                "Diagnosis"
            ]
        )

        label = int(
            metadata_row[
                "label"
            ]
        )

        # ----------------------------------------------------
        # Load
        # ----------------------------------------------------

        try:

            audio, sr = (
                load_audio(
                    wav_path
                )
            )

        except Exception as e:

            print(
                "\nERROR loading:",
                wav_path
            )

            print(e)

            skipped_files += 1

            continue

        # ----------------------------------------------------
        # Normalize
        # ----------------------------------------------------

        audio = (
            normalize_audio(
                audio
            )
        )

        # ----------------------------------------------------
        # Segment
        # ----------------------------------------------------

        beats = (
            segment_lungbeats(
                audio,
                sr
            )
        )

        if len(beats) == 0:

            skipped_files += 1

            continue

        recording_id = (
            wav_path.stem
        )

        # ----------------------------------------------------
        # Save beats/features
        # ----------------------------------------------------

        feature_dir = (
            FEATURE_ROOT
            / subject_id
            / recording_id
        )

        feature_dir.mkdir(
            parents=True,
            exist_ok=True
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

                    "feature_height":
                        int(
                            logmel.shape[0]
                        ),

                    "feature_width":
                        int(
                            logmel.shape[1]
                        )
                }
            )

            total_beats += 1

        processed_files += 1

        if (
            processed_files
            % 25
            == 0
        ):

            print(
                f"Processed WAV files: "
                f"{processed_files}"
            )

    # ========================================================
    # MANIFEST
    # ========================================================

    manifest = pd.DataFrame(
        rows
    )

    manifest_path = (
        OUTPUT_ROOT
        / "bracets_ild_healthy_logmel_manifest.csv"
    )

    manifest.to_csv(
        manifest_path,
        index=False
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n")
    print("=" * 80)
    print("PREPROCESSING COMPLETED")
    print("=" * 80)

    print(
        "\nSelected subjects:",
        len(
            selected_subjects
        )
    )

    print(
        "WAV files processed:",
        processed_files
    )

    print(
        "WAV files skipped:",
        skipped_files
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
        )

        print(
            "\nFeature shapes:"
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
            "\nLungBeats by subject:"
        )

        print(
            manifest.groupby(
                [
                    "subject_id",
                    "diagnosis"
                ]
            )
            .size()
            .to_string()
        )

    print(
        "\nManifest:"
    )

    print(
        manifest_path
    )

    print("\n")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()