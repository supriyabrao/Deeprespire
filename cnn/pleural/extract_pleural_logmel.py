import os
import numpy as np
import pandas as pd
import librosa


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"

PLEURAL_DATASET = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "pleural"
)

SEGMENT_ROOT = os.path.join(
    PLEURAL_DATASET,
    "segments"
)

FEATURE_ROOT = os.path.join(
    PLEURAL_DATASET,
    "logmel_features"
)

os.makedirs(
    FEATURE_ROOT,
    exist_ok=True
)


# ============================================================
# LOG-MEL CONFIGURATION
# Same configuration used for the Obstructive experiment
# ============================================================

TARGET_SR = 16000

N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512

POWER = 2.0


# ============================================================
# SEGMENT MANIFESTS
# ============================================================

MANIFESTS = {

    "train":
        os.path.join(
            PLEURAL_DATASET,
            "train_segments.csv"
        ),

    "validation":
        os.path.join(
            PLEURAL_DATASET,
            "validation_segments.csv"
        ),

    "test":
        os.path.join(
            PLEURAL_DATASET,
            "test_segments.csv"
        )
}


# ============================================================
# FEATURE NORMALIZATION
# ============================================================

def normalize_feature(
    feature
):

    mean = np.mean(
        feature
    )

    std = np.std(
        feature
    )

    if std < 1e-8:

        return (
            feature - mean
        )

    return (
        feature - mean
    ) / std


# ============================================================
# EXTRACT LOG-MEL
# ============================================================

def extract_logmel(
    audio_path
):

    # --------------------------------------------------------
    # Load audio
    # --------------------------------------------------------

    audio, sr = librosa.load(
        audio_path,
        sr=TARGET_SR,
        mono=True
    )


    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    audio = np.nan_to_num(
        audio
    )


    # --------------------------------------------------------
    # Mel spectrogram
    # --------------------------------------------------------

    mel = librosa.feature.melspectrogram(

        y=audio,

        sr=TARGET_SR,

        n_fft=N_FFT,

        hop_length=HOP_LENGTH,

        n_mels=N_MELS,

        power=POWER
    )


    # --------------------------------------------------------
    # Log scale
    # --------------------------------------------------------

    logmel = librosa.power_to_db(
        mel,
        ref=np.max
    )


    # --------------------------------------------------------
    # Standardization
    # --------------------------------------------------------

    logmel = normalize_feature(
        logmel
    )


    # --------------------------------------------------------
    # Float32
    # --------------------------------------------------------

    logmel = logmel.astype(
        np.float32
    )


    return logmel


# ============================================================
# PROCESS ONE SPLIT
# ============================================================

def process_split(
    split_name,
    manifest_path
):

    print()
    print("=" * 70)

    print(
        f"PROCESSING {split_name.upper()}"
    )

    print("=" * 70)


    # --------------------------------------------------------
    # Check manifest
    # --------------------------------------------------------

    if not os.path.exists(
        manifest_path
    ):

        raise FileNotFoundError(
            "Manifest not found:\n"
            + manifest_path
        )


    # --------------------------------------------------------
    # Read manifest
    # --------------------------------------------------------

    df = pd.read_csv(
        manifest_path
    )


    print()
    print(
        "Input segments :",
        len(df)
    )


    print()
    print(
        "Class distribution:"
    )


    print(
        df[
            "target"
        ].value_counts()
    )


    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    split_feature_dir = os.path.join(
        FEATURE_ROOT,
        split_name
    )


    os.makedirs(
        split_feature_dir,
        exist_ok=True
    )


    feature_paths = []

    failed = 0

    successful = 0


    # ========================================================
    # PROCESS EACH SEGMENT
    # ========================================================

    for index, row in df.iterrows():

        try:

            relative_segment_path = str(
                row[
                    "segment_path"
                ]
            )


            # ------------------------------------------------
            # Convert segment path to absolute path
            # ------------------------------------------------

            segment_path = os.path.join(
                SEGMENT_ROOT,
                relative_segment_path
            )


            if not os.path.isfile(
                segment_path
            ):

                raise FileNotFoundError(
                    "Segment file not found:\n"
                    + segment_path
                )


            # ------------------------------------------------
            # Extract feature
            # ------------------------------------------------

            feature = extract_logmel(
                segment_path
            )


            # ------------------------------------------------
            # Verify shape
            # ------------------------------------------------

            if feature.shape != (
                128,
                63
            ):

                print()
                print(
                    "WARNING: unexpected feature shape"
                )

                print(
                    "File:",
                    segment_path
                )

                print(
                    "Shape:",
                    feature.shape
                )


            # ------------------------------------------------
            # Generate feature filename
            # ------------------------------------------------

            base_name = os.path.splitext(
                os.path.basename(
                    segment_path
                )
            )[0]


            feature_filename = (
                base_name
                + ".npy"
            )


            feature_path = os.path.join(
                split_feature_dir,
                feature_filename
            )


            # ------------------------------------------------
            # Save feature
            # ------------------------------------------------

            np.save(
                feature_path,
                feature
            )


            feature_paths.append(
                os.path.relpath(
                    feature_path,
                    FEATURE_ROOT
                )
            )


            successful += 1


            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            if (
                successful % 100
                == 0
            ):

                print(
                    f"Processed "
                    f"{successful}/"
                    f"{len(df)}"
                )


        except Exception as e:

            failed += 1

            feature_paths.append(
                ""
            )


            print()
            print(
                "FEATURE EXTRACTION FAILED"
            )


            print(
                "Segment:",
                row.get(
                    "segment_path",
                    "UNKNOWN"
                )
            )


            print(
                "Error:",
                e
            )


    # ========================================================
    # ADD FEATURE PATH
    # ========================================================

    df[
        "feature_path"
    ] = feature_paths


    # ========================================================
    # SAVE UPDATED MANIFEST
    # ========================================================

    output_manifest = os.path.join(
        PLEURAL_DATASET,
        f"{split_name}_logmel_manifest.csv"
    )


    df.to_csv(
        output_manifest,
        index=False
    )


    # ========================================================
    # SAVE FEATURE SUMMARY
    # ========================================================

    summary = {

        "split":
            split_name,

        "input_segments":
            len(df),

        "successful":
            successful,

        "failed":
            failed,

        "feature_shape":
            "(128, 63)",

        "sample_rate":
            TARGET_SR,

        "n_mels":
            N_MELS,

        "n_fft":
            N_FFT,

        "hop_length":
            HOP_LENGTH
    }


    print()
    print(
        "Input segments :",
        len(df)
    )

    print(
        "Successful     :",
        successful
    )

    print(
        "Failed         :",
        failed
    )

    print()
    print(
        "Feature shape expected :",
        "(128, 63)"
    )

    print()
    print(
        "Manifest saved:"
    )

    print(
        output_manifest
    )


    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("PLEURAL LOG-MEL FEATURE EXTRACTION")
    print("=" * 70)


    print()
    print(
        "Project Root :",
        PROJECT_ROOT
    )


    print(
        "Dataset Root :",
        PLEURAL_DATASET
    )


    print(
        "Segment Root :",
        SEGMENT_ROOT
    )


    print(
        "Feature Root :",
        FEATURE_ROOT
    )


    print()
    print(
        "Target Sample Rate :",
        TARGET_SR
    )


    print(
        "N_MELS             :",
        N_MELS
    )


    print(
        "N_FFT              :",
        N_FFT
    )


    print(
        "HOP_LENGTH         :",
        HOP_LENGTH
    )


    # ========================================================
    # PROCESS ALL SPLITS
    # ========================================================

    summaries = []


    for split_name, manifest_path in MANIFESTS.items():

        summary = process_split(
            split_name,
            manifest_path
        )


        summaries.append(
            summary
        )


    # ========================================================
    # SAVE SUMMARY
    # ========================================================

    summary_df = pd.DataFrame(
        summaries
    )


    summary_path = os.path.join(
        PLEURAL_DATASET,
        "logmel_extraction_summary.csv"
    )


    summary_df.to_csv(
        summary_path,
        index=False
    )


    # ========================================================
    # FINAL TOTALS
    # ========================================================

    total_input = int(
        summary_df[
            "input_segments"
        ].sum()
    )


    total_successful = int(
        summary_df[
            "successful"
        ].sum()
    )


    total_failed = int(
        summary_df[
            "failed"
        ].sum()
    )


    print()
    print("=" * 70)
    print("LOG-MEL EXTRACTION COMPLETED")
    print("=" * 70)


    print()
    print(
        summary_df.to_string(
            index=False
        )
    )


    print()
    print(
        "TOTAL INPUT SEGMENTS :",
        total_input
    )


    print(
        "TOTAL SUCCESSFUL     :",
        total_successful
    )


    print(
        "TOTAL FAILED         :",
        total_failed
    )


    print()
    print(
        "Summary saved:"
    )


    print(
        summary_path
    )


    # ========================================================
    # FINAL CHECK
    # ========================================================

    if (

        total_input == 2894

        and

        total_successful == 2894

        and

        total_failed == 0

    ):

        print()
        print(
            "ALL 2,894 SEGMENTS "
            "SUCCESSFULLY CONVERTED "
            "TO LOG-MEL FEATURES."
        )


        print()
        print(
            "NEXT STEP:"
        )


        print(
            "Verify feature shapes and class "
            "distributions before model training."
        )


    else:

        print()
        print(
            "WARNING:"
        )


        print(
            "Not all segments produced valid features."
        )


        print(
            "DO NOT START MODEL TRAINING YET."
        )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()