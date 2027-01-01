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

SAMPLE_RATE = 4000

# ------------------------------------------------------------
# LungBeat definition
# ------------------------------------------------------------

LUNGBEAT_DURATION_SEC = 2.0
HOP_DURATION_SEC = 1.0

LUNGBEAT_SAMPLES = int(
    SAMPLE_RATE * LUNGBEAT_DURATION_SEC
)

HOP_SAMPLES = int(
    SAMPLE_RATE * HOP_DURATION_SEC
)


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("RESTRICTIVE LUNGBEAT EXTRACTION")
print("=" * 80)

print("\nProject Root:")
print(PROJECT_ROOT)

print("\nFold Root:")
print(FOLDS_ROOT)

print("\nOutput Root:")
print(OUTPUT_ROOT)

print("\nLungBeat duration :", LUNGBEAT_DURATION_SEC, "sec")
print("LungBeat hop      :", HOP_DURATION_SEC, "sec")
print("Sample rate       :", SAMPLE_RATE, "Hz")
print("Samples/LungBeat  :", LUNGBEAT_SAMPLES)
print("Samples/Hop       :", HOP_SAMPLES)


# ============================================================
# VALIDATION
# ============================================================

if not FOLDS_ROOT.exists():
    raise FileNotFoundError(
        f"Fold directory not found:\n{FOLDS_ROOT}"
    )

# ------------------------------------------------------------
# Remove old derived LungBeat directory
# ------------------------------------------------------------

if OUTPUT_ROOT.exists():

    print("\nExisting LungBeat directory found.")
    print("Removing old derived LungBeat data...")

    import shutil

    shutil.rmtree(
        OUTPUT_ROOT
    )

    print("Old LungBeat directory removed.")


OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(audio_path):

    signal, sr = sf.read(
        str(audio_path),
        always_2d=False
    )

    # --------------------------------------------------------
    # Stereo -> mono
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
            f"Expected {SAMPLE_RATE} Hz, "
            f"but found {sr} Hz:\n"
            f"{audio_path}"
        )

    # --------------------------------------------------------
    # Clean invalid values
    # --------------------------------------------------------

    signal = np.nan_to_num(
        signal,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return signal, sr


# ============================================================
# LUNGBEAT EXTRACTION
# ============================================================

def extract_lungbeats(signal):

    n_samples = len(signal)

    if n_samples < LUNGBEAT_SAMPLES:

        return []

    segments = []

    start = 0
    index = 0

    while (
        start + LUNGBEAT_SAMPLES
        <= n_samples
    ):

        end = (
            start
            + LUNGBEAT_SAMPLES
        )

        segment = signal[
            start:end
        ]

        segments.append(
            {
                "lungbeat_index": index,
                "start_sample": start,
                "end_sample": end,
                "start_sec":
                    start / SAMPLE_RATE,
                "end_sec":
                    end / SAMPLE_RATE,
                "audio": segment
            }
        )

        start += HOP_SAMPLES
        index += 1

    return segments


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
        FOLDS_ROOT
        / f"fold_{fold}"
        / f"{split}_manifest.csv"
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
        "\nRecordings:",
        len(manifest)
    )

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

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
    # Output
    # --------------------------------------------------------

    split_output = (
        OUTPUT_ROOT
        / f"fold_{fold}"
        / split
    )

    split_output.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    failed = []

    total_lungbeats = 0

    processed_recordings = 0

    # ========================================================
    # RECORDINGS
    # ========================================================

    for number, row in enumerate(
        manifest.itertuples(
            index=False
        ),
        start=1
    ):

        recording_id = str(
            row.recording_id
        )

        subject_id = str(
            row.subject_id
        )

        audio_path = Path(
            row.audio_path
        )

        print(
            f"[{number:03d}/{len(manifest):03d}] "
            f"{recording_id} | "
            f"Subject {subject_id}"
        )

        if not audio_path.exists():

            print(
                "    ERROR: audio file not found"
            )

            failed.append(
                {
                    "fold": fold,
                    "split": split,
                    "subject_id": subject_id,
                    "recording_id":
                        recording_id,
                    "reason":
                        "Audio file not found",
                    "audio_path":
                        str(audio_path)
                }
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

            if len(lungbeats) == 0:

                print(
                    "    ERROR: "
                    "recording shorter than "
                    "2 seconds"
                )

                failed.append(
                    {
                        "fold": fold,
                        "split": split,
                        "subject_id":
                            subject_id,
                        "recording_id":
                            recording_id,
                        "reason":
                            "Recording shorter "
                            "than 2 seconds",
                        "audio_path":
                            str(audio_path)
                    }
                )

                continue

            # ------------------------------------------------
            # Recording directory
            # ------------------------------------------------

            recording_output = (
                split_output
                / subject_id
                / recording_id
            )

            recording_output.mkdir(
                parents=True,
                exist_ok=True
            )

            # ------------------------------------------------
            # Save individual LungBeats
            # ------------------------------------------------

            for beat in lungbeats:

                index = beat[
                    "lungbeat_index"
                ]

                filename = (
                    f"lungbeat_"
                    f"{index:04d}.wav"
                )

                output_path = (
                    recording_output
                    / filename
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
                            subject_id,

                        "recording_id":
                            recording_id,

                        "recording_prefix":
                            getattr(
                                row,
                                "recording_prefix",
                                ""
                            ),

                        "target":
                            str(row.target),

                        "lungbeat_index":
                            index,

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
                            str(audio_path),

                        "lungbeat_path":
                            str(output_path)
                    }
                )

            total_lungbeats += len(
                lungbeats
            )

            processed_recordings += 1

            print(
                f"    Duration   : "
                f"{duration_sec:.2f} sec"
            )

            print(
                f"    LungBeats  : "
                f"{len(lungbeats)}"
            )

        except Exception as e:

            print(
                "    ERROR:",
                e
            )

            failed.append(
                {
                    "fold": fold,
                    "split": split,
                    "subject_id":
                        subject_id,
                    "recording_id":
                        recording_id,
                    "reason":
                        str(e),
                    "audio_path":
                        str(audio_path)
                }
            )

    # ========================================================
    # SAVE MANIFEST
    # ========================================================

    lungbeat_df = pd.DataFrame(
        rows
    )

    manifest_output = (
        split_output
        / f"{split}_lungbeat_manifest.csv"
    )

    lungbeat_df.to_csv(
        manifest_output,
        index=False
    )

    # ========================================================
    # SAVE FAILURES
    # ========================================================

    failure_output = (
        split_output
        / f"{split}_lungbeat_failures.csv"
    )

    pd.DataFrame(
        failed
    ).to_csv(
        failure_output,
        index=False
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\nSplit summary:")

    print(
        "Recordings processed:",
        processed_recordings
    )

    print(
        "LungBeats generated :",
        total_lungbeats
    )

    print(
        "Failures            :",
        len(failed)
    )

    if not lungbeat_df.empty:

        print(
            "\nLungBeats by target:"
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

        counts = (
            lungbeat_df
            .groupby(
                "recording_id"
            )
            .size()
        )

        print(
            counts.describe()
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
# PROCESS ALL FOLDS
# ============================================================

all_results = []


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

            all_results.append(
                result
            )


# ============================================================
# COMBINED MANIFEST
# ============================================================

if all_results:

    combined = pd.concat(
        all_results,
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
        "\nLungBeats by fold and split:"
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
        "\nLungBeats by target:"
    )

    print(
        combined[
            "target"
        ]
        .value_counts()
        .to_string()
    )

    print(
        "\nLungBeats by recording type:"
    )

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
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        "\nSample rate:"
    )

    print(
        combined[
            "sample_rate"
        ]
        .value_counts()
        .to_string()
    )


# ============================================================
# FINAL VALIDATION
# ============================================================

if not combined.empty:

    # --------------------------------------------------------
    # Duration
    # --------------------------------------------------------

    if not np.allclose(
        combined["duration_sec"],
        LUNGBEAT_DURATION_SEC
    ):

        raise RuntimeError(
            "Some LungBeats are not exactly 2 seconds."
        )

    # --------------------------------------------------------
    # Sample count
    # --------------------------------------------------------

    if not (
        combined["sample_count"]
        == LUNGBEAT_SAMPLES
    ).all():

        raise RuntimeError(
            "Some LungBeats have incorrect "
            "sample counts."
        )

    # --------------------------------------------------------
    # Sample rate
    # --------------------------------------------------------

    if not (
        combined["sample_rate"]
        == SAMPLE_RATE
    ).all():

        raise RuntimeError(
            "Some LungBeats have incorrect "
            "sample rates."
        )

    # --------------------------------------------------------
    # Subject-level leakage check
    # --------------------------------------------------------

    for fold in range(1, 5):

        fold_df = combined[
            combined["fold"] == fold
        ]

        split_subjects = {}

        for split in [
            "train",
            "validation",
            "test"
        ]:

            split_subjects[split] = set(
                fold_df[
                    fold_df["split"]
                    == split
                ]["subject_id"]
                .unique()
            )

        assert not (
            split_subjects["train"]
            & split_subjects["validation"]
        )

        assert not (
            split_subjects["train"]
            & split_subjects["test"]
        )

        assert not (
            split_subjects["validation"]
            & split_subjects["test"]
        )


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 80)
print("LUNGBEAT EXTRACTION COMPLETED SUCCESSFULLY")
print("=" * 80)

print(
    "\nOutput directory:"
)

print(
    OUTPUT_ROOT
)

print(
    "\nCombined manifest:"
)

print(
    combined_output
)

print(
    "\nConfiguration:"
)

print(
    "LungBeat duration = 2.0 sec"
)

print(
    "Hop               = 1.0 sec"
)

print(
    "Sample rate       = 4000 Hz"
)

print(
    "\nSubject-level leakage checks: PASSED"
)

print(
    "\nIMPORTANT:"
)

print(
    "Do NOT generate Log-Mel features yet."
)

print(
    "Verify this complete output first."
)