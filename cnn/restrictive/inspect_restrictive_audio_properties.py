from pathlib import Path
import wave
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

AUDIO_ROOT = Path(
    r"C:\Users\supri\Desktop\restrictive\lung_fibrosis\Audio Files"
)

OUTPUT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
    r"\datasets\restrictive\manifests"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = (
    OUTPUT_ROOT
    / "restrictive_audio_properties.csv"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 75)
print("RESTRICTIVE AUDIO PROPERTY INSPECTION")
print("=" * 75)

print("\nAudio Root:")
print(AUDIO_ROOT)

if not AUDIO_ROOT.exists():
    raise FileNotFoundError(
        f"Audio directory not found:\n{AUDIO_ROOT}"
    )


# ============================================================
# FIND WAV FILES
# ============================================================

wav_files = sorted(
    AUDIO_ROOT.glob("*.wav")
)

print(
    "\nWAV files found:",
    len(wav_files)
)


# ============================================================
# READ WAV PROPERTIES
# ============================================================

rows = []

for i, path in enumerate(
    wav_files,
    start=1
):

    try:

        with wave.open(
            str(path),
            "rb"
        ) as wav:

            channels = (
                wav.getnchannels()
            )

            sample_rate = (
                wav.getframerate()
            )

            sample_width = (
                wav.getsampwidth()
            )

            frame_count = (
                wav.getnframes()
            )

            duration = (
                frame_count
                / sample_rate
                if sample_rate > 0
                else 0
            )

            compression = (
                wav.getcomptype()
            )

            rows.append(
                {
                    "filename": path.name,
                    "audio_path":
                        str(path.resolve()),
                    "channels": channels,
                    "sample_rate": sample_rate,
                    "sample_width_bytes":
                        sample_width,
                    "bit_depth":
                        sample_width * 8,
                    "frames": frame_count,
                    "duration_sec":
                        duration,
                    "compression":
                        compression,
                    "read_status":
                        "OK"
                }
            )

    except Exception as e:

        rows.append(
            {
                "filename": path.name,
                "audio_path":
                    str(path.resolve()),
                "channels": None,
                "sample_rate": None,
                "sample_width_bytes": None,
                "bit_depth": None,
                "frames": None,
                "duration_sec": None,
                "compression": None,
                "read_status":
                    f"ERROR: {e}"
            }
        )


df = pd.DataFrame(rows)


# ============================================================
# BASIC SUMMARY
# ============================================================

print("\n")
print("=" * 75)
print("AUDIO PROPERTY SUMMARY")
print("=" * 75)

print(
    "\nRead successfully:",
    (df["read_status"] == "OK").sum()
)

print(
    "Read errors:",
    (df["read_status"] != "OK").sum()
)


# ============================================================
# SAMPLE RATE
# ============================================================

print("\nSample-rate distribution:")

print(
    df[
        "sample_rate"
    ]
    .value_counts()
    .sort_index()
    .to_string()
)


# ============================================================
# CHANNELS
# ============================================================

print("\nChannel distribution:")

print(
    df[
        "channels"
    ]
    .value_counts()
    .sort_index()
    .to_string()
)


# ============================================================
# BIT DEPTH
# ============================================================

print("\nBit-depth distribution:")

print(
    df[
        "bit_depth"
    ]
    .value_counts()
    .sort_index()
    .to_string()
)


# ============================================================
# DURATION
# ============================================================

print("\nDuration statistics:")

print(
    df[
        "duration_sec"
    ].describe()
    .to_string()
)


# ============================================================
# DURATION RANGE
# ============================================================

print(
    "\nShortest recording:",
    df.loc[
        df["duration_sec"].idxmin(),
        "duration_sec"
    ],
    "sec"
)

print(
    "Longest recording:",
    df.loc[
        df["duration_sec"].idxmax(),
        "duration_sec"
    ],
    "sec"
)


# ============================================================
# RECORDING PREFIX
# ============================================================

def get_prefix(filename):

    stem = Path(
        filename
    ).stem

    if stem.startswith("BP"):
        return "BP"

    if stem.startswith("DP"):
        return "DP"

    if stem.startswith("EP"):
        return "EP"

    return "OTHER"


df["recording_type"] = (
    df["filename"]
    .apply(get_prefix)
)


print("\nRecording type counts:")

print(
    df[
        "recording_type"
    ]
    .value_counts()
    .sort_index()
    .to_string()
)


# ============================================================
# DURATION BY RECORDING TYPE
# ============================================================

print("\nDuration by recording type:")

duration_by_type = (
    df.groupby(
        "recording_type"
    )["duration_sec"]
    .agg(
        [
            "count",
            "min",
            "median",
            "mean",
            "max"
        ]
    )
)

print(
    duration_by_type.to_string()
)


# ============================================================
# OUTLIERS
# ============================================================

print("\nVery short recordings (<5 sec):")

short = df[
    df["duration_sec"] < 5
]

print(
    len(short)
)

if not short.empty:

    print(
        short[
            [
                "filename",
                "duration_sec"
            ]
        ].to_string(
            index=False
        )
    )


print("\nVery long recordings (>120 sec):")

long = df[
    df["duration_sec"] > 120
]

print(
    len(long)
)

if not long.empty:

    print(
        long[
            [
                "filename",
                "duration_sec"
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 75)
print("AUDIO PROPERTY INSPECTION COMPLETED")
print("=" * 75)

print("\nSaved:")
print(OUTPUT_FILE)

print(
    "\nDo NOT segment the audio yet."
)

print(
    "Use this output to determine the LungBeat "
    "segmentation parameters."
)