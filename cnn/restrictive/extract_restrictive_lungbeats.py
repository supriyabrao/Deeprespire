from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

FOLDS_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "restrictive"
    / "folds"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "restrictive"
    / "lungbeats"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

SAMPLE_RATE = 4000

LUNGBEAT_DURATION_SEC = 2.0

HOP_DURATION_SEC = 1.0

LUNGBEAT_SAMPLES = int(
    SAMPLE_RATE
    * LUNGBEAT_DURATION_SEC
)

HOP_SAMPLES = int(
    SAMPLE_RATE
    * HOP_DURATION_SEC
)


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("RESTRICTIVE LUNGBEAT EXTRACTION")
print("=" * 80)

print("\nProject Root:")
print(PROJECT_ROOT)

print("\nFolds Root:")
print(FOLDS_ROOT)

print("\nLungBeat duration:")
print(
    f"{LUNGBEAT_DURATION_SEC:.1f} seconds"
)

print("\nLungBeat hop:")
print(
    f"{HOP_DURATION_SEC:.1f} seconds"
)

print("\nSample rate:")
print(
    f"{SAMPLE_RATE} Hz"
)

print("\nSamples per LungBeat:")
print(
    LUNGBEAT_SAMPLES
)

print("\nSamples per hop:")
print(
    HOP_SAMPLES
)


# ============================================================
# VALIDATE FOLDS
# ============================================================

if not FOLDS_ROOT.exists():

    raise FileNotFoundError(
        f"Fold directory not found:\n{FOLDS_ROOT}"
    )


# ============================================================
# AUDIO LOADER
# ============================================================

def load_audio(
    audio_path
):

    signal, sr = sf.read(
        str(audio_path),
        always_2d=False
    )

    # --------------------------------------------------------
    # Convert stereo -> mono if necessary
    # --------------------------------------------------------

    if signal.ndim == 2:

        signal = np.mean(
            signal,
            axis=1
        )

    signal = np.asarray(
        signal,
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Verify sample rate
    # --------------------------------------------------------

    if sr != SAMPLE_RATE:

        raise ValueError(
            f"Unexpected sample rate "
            f"{sr} Hz in:\n{audio_path}"
        )

    # --------------------------------------------------------
    # Remove NaN / Inf
    # --------------------------------------------------------

    signal = np.nan_to_num(
        signal,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return (
        signal,
        sr
    )


# ============================================================
# EXTRACT LUNGBEATS
# ============================================================

def extract_lungbeats(
    signal
):

    n_samples = len(
        signal
    )

    if n_samples < LUNGBEAT_SAMPLES:

        return []

    starts = range(
        0,
        n_samples
        - LUNGBEAT_SAMPLES
        + 1,
        HOP_SAMPLES
    )

    lungbeats = []

    for index, start in enumerate(
        starts
    ):

        end = (
            start
            + LUNGBEAT_SAMPLES
        )

        segment = signal[
            start:end
        ]

        if len(segment) != (
            LUNGBEAT_SAMPLES
        ):
            continue

        start_sec = (
            start
            / SAMPLE_RATE
        )

        end_sec = (
            end
            / SAMPLE_RATE
        )

        lungbeats.append(
            {
                "lungbeat_index":
                    index,
                "start_sample":
                    start,
                "end_sample":
                    end,
                "start_sec":
                    start_sec,
                "end_sec":
                    end_sec,
                "audio":
                    segment
            }
        )

    return lungbeats


# ============================================================
# PROCESS ONE MANIFEST
# ============================================================

def process_manifest(
    manifest_path,
    fold,
    split
):

    print("\n")
    print("-" * 80)

    print(
        f"FOLD {fold} | {split.upper()}"
    )

    print("-" * 80)

    print(
        "\nManifest:"
    )

    print(
        manifest_path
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
        "\nRecordings:",
        len(manifest)
    )

    if manifest.empty:

        raise ValueError(
            "Manifest is empty."
        )

    required_columns = [
        "subject_id",
        "recording_id",
        "target",
        "audio_path"
    ]

    missing = [
        c
        for c in required_columns
        if c not in manifest.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    output_dir = (
        OUTPUT_ROOT
        / f"fold_{fold}"
        / split
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    total_lungbeats = 0

    processed_recordings = 0

    failed_recordings = []

    # --------------------------------------------------------
    # Process recordings
    # --------------------------------------------------------

    for recording_number, row in enumerate(
        manifest.itertuples(
            index=False
        ),
        start=1
    ):

        audio_path = Path(
            row.audio_path
        )

        print(
            f"[{recording_number:03d}/"
            f"{len(manifest):03d}] "
            f"{row.recording_id}"
        )

        if not audio_path.exists():

            failed_recordings.append(
                {
                    "recording_id":
                        row.recording_id,
                    "reason":
                        "Audio file not found",
                    "audio_path":
                        str(audio_path)
                }
            )

            print(
                "    ERROR: audio file missing"
            )

            continue

        try:

            signal, sr = load_audio(
                audio_path
            )

            duration_sec = (
                len(signal)
                / sr
            )

            lungbeats = (
                extract_lungbeats(
                    signal
                )
            )

            if not lungbeats:

                failed_recordings.append(
                    {
                        "recording_id":
                            row.recording_id,
                        "reason":
                            "Recording shorter than "
                            "2 seconds",
                        "audio_path":
                            str(audio_path)
                    }
                )

                print(
                    "    WARNING: "
                    "no LungBeats generated"
                )

                continue

            # ------------------------------------------------
            # Recording directory
            # ------------------------------------------------

            recording_dir = (
                output_dir
                / str(row.subject_id)
                / str(row.recording_id)
            )

            recording_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # ------------------------------------------------
            # Save LungBeats
            # ------------------------------------------------

            for beat in lungbeats:

                lungbeat_index = (
                    beat["lungbeat_index"]
                )

                output_filename = (
                    f"lungbeat_"
                    f"{lungbeat_index:04d}.wav"
                )

                output_path = (
                    recording_dir
                    / output_filename
                )

                sf.write(
                    str(output_path),
                    beat["audio"],
                    SAMPLE_RATE,
                    subtype="PCM_16"
                )

                rows.append(
                    {
                        "fold":
                            fold,

                        "split":
                            split,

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

                        "original_label":
                            getattr(
                                row,
                                "original_label",
                                ""
                            ),

                        "lungbeat_index":
                            lungbeat_index,

                        "start_sec":
                            beat["start_sec"],

                        "end_sec":
                            beat["end_sec"],

                        "duration_sec":
                            LUNGBEAT_DURATION_SEC,

                        "sample_rate":
                            SAMPLE_RATE,

                        "sample_count":
                            LUNGBEAT_SAMPLES,

                        "source_audio_path":
                            str(
                                audio_path
                            ),

                        "lungbeat_path":
                            str(
                                output_path
                            )
                    }
                )

            total_lungbeats += (
                len(lungbeats)
            )

            processed_recordings += 1

            print(
                f"    Duration : "
                f"{duration_sec:.2f} sec"
            )

            print(
                f"    LungBeats: "
                f"{len(lungbeats)}"
            )

        except Exception as e:

            failed_recordings.append(
                {
                    "recording_id":
                        row.recording_id,
                    "reason":
                        str(e),
                    "audio_path":
                        str(audio_path)
                }
            )

            print(
                "    ERROR:",
                e
            )

    # --------------------------------------------------------
    # Save manifest
    # --------------------------------------------------------

    lungbeat_df = pd.DataFrame(
        rows
    )

    manifest_output = (
        output_dir
        / f"{split}_lungbeat_manifest.csv"
    )

    lungbeat_df.to_csv(
        manifest_output,
        index=False
    )

    # --------------------------------------------------------
    # Save failures
    # --------------------------------------------------------

    failure_output = (
        output_dir
        / f"{split}_lungbeat_failures.csv"
    )

    pd.DataFrame(
        failed_recordings
    ).to_csv(
        failure_output,
        index=False
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print(
        "\n"
        f"{split.upper()} SUMMARY"
    )

    print(
        "Recordings processed :",
        processed_recordings
    )

    print(
        "LungBeats generated  :",
        total_lungbeats
    )

    print(
        "Failed recordings    :",
        len(failed_recordings)
    )

    if not lungbeat_df.empty:

        print(
            "\nTarget distribution:"
        )

        print(
            lungbeat_df[
                "target"
            ]
            .value_counts()
            .to_string()
        )

        print(
            "\nLungBeats per recording:"
        )

        recording_counts = (
            lungbeat_df
            .groupby(
                "recording_id"
            )
            .size()
        )

        print(
            recording_counts.describe()
            .to_string()
        )

    print(
        "\nManifest saved:"
    )

    print(
        manifest_output
    )

    return lungbeat_df


# ============================================================
# PROCESS ALL FOUR FOLDS
# ============================================================

all_fold_rows = []


for fold in range(
    1,
    5
):

    for split in [
        "train",
        "validation",
        "test"
    ]:

        manifest_path = (
            FOLDS_ROOT
            / f"fold_{fold}"
            / f"{split}_manifest.csv"
        )

        result = process_manifest(
            manifest_path,
            fold,
            split
        )

        if not result.empty:

            all_fold_rows.append(
                result
            )


# ============================================================
# COMBINED MANIFEST
# ============================================================

if all_fold_rows:

    combined = pd.concat(
        all_fold_rows,
        ignore_index=True
    )

else:

    combined = pd.DataFrame()


combined_output = (
    OUTPUT_ROOT
    / "restrictive_all_lungbeats.csv"
)

combined.to_csv(
    combined_output,
    index=False
)


# ============================================================
# GLOBAL SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("GLOBAL LUNGBEAT SUMMARY")
print("=" * 80)

print(
    "\nTotal LungBeats:",
    len(combined)
)

if not combined.empty:

    print(
        "\nBy fold:"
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
        "\nBy target:"
    )

    print(
        combined[
            "target"
        ]
        .value_counts()
        .to_string()
    )

    print(
        "\nBy recording type:"
    )

    if (
        "recording_prefix"
        in combined.columns
    ):

        print(
            combined[
                "recording_prefix"
            ]
            .value_counts()
            .sort_index()
            .to_string()
        )

    print(
        "\nLungBeat duration:"
    )

    print(
        combined[
            "duration_sec"
        ].value_counts()
        .sort_index()
        .to_string()
    )


# ============================================================
# FINAL VALIDATION
# ============================================================

if not combined.empty:

    # Every LungBeat must be exactly 2 seconds

    bad_duration = combined[
        ~np.isclose(
            combined[
                "duration_sec"
            ],
            LUNGBEAT_DURATION_SEC
        )
    ]

    if not bad_duration.empty:

        raise RuntimeError(
            "Incorrect LungBeat duration detected."
        )

    # Every LungBeat must have correct sample count

    bad_samples = combined[
        combined[
            "sample_count"
        ] != LUNGBEAT_SAMPLES
    ]

    if not bad_samples.empty:

        raise RuntimeError(
            "Incorrect LungBeat sample count detected."
        )

    # Every LungBeat must have correct sample rate

    bad_sr = combined[
        combined[
            "sample_rate"
        ] != SAMPLE_RATE
    ]

    if not bad_sr.empty:

        raise RuntimeError(
            "Incorrect sample rate detected."
        )


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 80)
print("LUNGBEAT EXTRACTION COMPLETED")
print("=" * 80)

print(
    "\nCombined manifest:"
)

print(
    combined_output
)

print(
    "\nLungBeat files:"
)

print(
    OUTPUT_ROOT
)

print(
    "\nConfiguration:"
)

print(
    "LungBeat = 2.0 seconds"
)

print(
    "Hop      = 1.0 second"
)

print(
    "Sample rate = 4000 Hz"
)

print(
    "\nIMPORTANT:"
)

print(
    "No test labels were used to create or modify "
    "the LungBeat segmentation."
)

print(
    "Subject-level fold assignments were preserved."
)

print(
    "Do NOT generate Log-Mel features yet until "
    "this output has been verified."
)