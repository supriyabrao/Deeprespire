from pathlib import Path
import re
import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, find_peaks


# ============================================================
# CONFIGURATION
# ============================================================

AUDIO_ROOT = Path(
    r"C:\Users\supri\Desktop\restrictive\lung_fibrosis\Audio Files"
)

OUTPUT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
    r"\datasets\restrictive\segmentation_diagnostics"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

SAMPLE_RATE = 4000


# ============================================================
# AUDIO PREPROCESSING
# ============================================================

def bandpass_filter(
    signal,
    sr,
    low=80,
    high=1800
):

    nyquist = sr / 2

    high = min(
        high,
        nyquist - 50
    )

    sos = butter(
        6,
        [low, high],
        btype="bandpass",
        fs=sr,
        output="sos"
    )

    return sosfiltfilt(
        sos,
        signal
    )


# ============================================================
# RESPIRATORY ENERGY ENVELOPE
# ============================================================

def compute_envelope(
    signal,
    sr
):

    filtered = bandpass_filter(
        signal,
        sr
    )

    # Short-time RMS
    frame_length = int(
        0.05 * sr
    )

    hop_length = int(
        0.025 * sr
    )

    rms = librosa.feature.rms(
        y=filtered,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True
    )[0]

    times = librosa.frames_to_time(
        np.arange(len(rms)),
        sr=sr,
        hop_length=hop_length
    )

    # Smooth approximately 250 ms
    smooth_window = max(
        3,
        int(
            0.25
            / (
                hop_length
                / sr
            )
        )
    )

    kernel = np.ones(
        smooth_window
    ) / smooth_window

    envelope = np.convolve(
        rms,
        kernel,
        mode="same"
    )

    # Normalize
    envelope = (
        envelope
        - envelope.min()
    )

    maximum = envelope.max()

    if maximum > 0:

        envelope = (
            envelope
            / maximum
        )

    return (
        filtered,
        envelope,
        times
    )


# ============================================================
# RESPIRATORY CYCLE CANDIDATE DETECTION
# ============================================================

def detect_cycles(
    envelope,
    times
):

    # Candidate peaks represent high-energy
    # respiratory activity.
    #
    # We intentionally use conservative parameters.
    #
    # Minimum separation = 1.0 sec
    # because normal respiratory cycles are
    # substantially slower than speech/music events.

    peaks, properties = find_peaks(
        envelope,
        distance=40,
        prominence=0.08
    )

    peak_times = (
        times[peaks]
    )

    return (
        peaks,
        peak_times,
        properties
    )


# ============================================================
# SELECT REPRESENTATIVE RECORDINGS
# ============================================================

all_files = sorted(
    AUDIO_ROOT.glob("*.wav")
)

if not all_files:

    raise RuntimeError(
        "No WAV files found."
    )


def get_metadata(path):

    stem = path.stem

    match = re.match(
        r"^(BP|DP|EP)(\d+)_(.*)$",
        stem,
        re.IGNORECASE
    )

    if not match:

        return {
            "prefix": "UNKNOWN",
            "subject": "UNKNOWN",
            "diagnosis": "UNKNOWN"
        }

    prefix = (
        match.group(1)
        .upper()
    )

    subject = (
        match.group(2)
    )

    remainder = (
        match.group(3)
    )

    diagnosis = (
        remainder
        .split(",")[0]
        .strip()
    )

    return {
        "prefix": prefix,
        "subject": subject,
        "diagnosis": diagnosis
    }


metadata = []

for path in all_files:

    m = get_metadata(
        path
    )

    metadata.append(
        {
            "path": path,
            **m
        }
    )


meta_df = pd.DataFrame(
    metadata
)


# ============================================================
# REPRESENTATIVE SAMPLE
# ============================================================

# Pure fibrosis subjects:
fibrosis_subjects = [
    "23",
    "26",
    "52",
    "105"
]

# Normal subjects:
normal_subjects = [
    "30",
    "71",
    "83",
    "99"
]

selected = []

for subject in (
    fibrosis_subjects
    + normal_subjects
):

    for prefix in [
        "BP",
        "DP",
        "EP"
    ]:

        candidates = meta_df[
            (
                meta_df["subject"]
                == subject
            )
            &
            (
                meta_df["prefix"]
                == prefix
            )
        ]

        if not candidates.empty:

            selected.append(
                candidates.iloc[0]
            )


selected_df = pd.DataFrame(
    selected
)


print("=" * 75)
print("LUNGBEAT SEGMENTATION DIAGNOSTIC")
print("=" * 75)

print(
    "\nRepresentative recordings:",
    len(selected_df)
)


# ============================================================
# PROCESS REPRESENTATIVE RECORDINGS
# ============================================================

summary_rows = []


for _, row in selected_df.iterrows():

    path = row["path"]

    try:

        signal, sr = librosa.load(
            str(path),
            sr=SAMPLE_RATE,
            mono=True
        )

        filtered, envelope, times = (
            compute_envelope(
                signal,
                sr
            )
        )

        peaks, peak_times, properties = (
            detect_cycles(
                envelope,
                times
            )
        )

        duration = (
            len(signal)
            / sr
        )

        print(
            f"\n{path.name}"
        )

        print(
            f"  Subject   : {row['subject']}"
        )

        print(
            f"  Type      : {row['prefix']}"
        )

        print(
            f"  Diagnosis : {row['diagnosis']}"
        )

        print(
            f"  Duration  : {duration:.2f} sec"
        )

        print(
            f"  Candidates: {len(peaks)}"
        )

        if len(peak_times) > 0:

            print(
                "  Peak times:",
                np.round(
                    peak_times,
                    2
                )
            )

        # ----------------------------------------------------
        # PLOT
        # ----------------------------------------------------

        time_audio = (
            np.arange(
                len(signal)
            )
            / sr
        )

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(14, 7),
            sharex=True
        )

        axes[0].plot(
            time_audio,
            signal
        )

        axes[0].set_title(
            f"{path.name} - Lung Sound"
        )

        axes[0].set_ylabel(
            "Amplitude"
        )

        axes[1].plot(
            times,
            envelope
        )

        if len(peak_times) > 0:

            axes[1].scatter(
                peak_times,
                envelope[peaks],
                marker="x",
                s=70
            )

        axes[1].set_title(
            "Smoothed Respiratory Energy Envelope"
        )

        axes[1].set_xlabel(
            "Time (seconds)"
        )

        axes[1].set_ylabel(
            "Normalized Energy"
        )

        plt.tight_layout()

        output_name = (
            path.stem
            + "_segmentation_diagnostic.png"
        )

        output_path = (
            OUTPUT_ROOT
            / output_name
        )

        plt.savefig(
            output_path,
            dpi=150
        )

        plt.close()

        summary_rows.append(
            {
                "filename":
                    path.name,
                "subject":
                    row["subject"],
                "recording_type":
                    row["prefix"],
                "diagnosis":
                    row["diagnosis"],
                "duration_sec":
                    duration,
                "candidate_cycles":
                    len(peaks),
                "candidate_peak_times":
                    "|".join(
                        [
                            f"{x:.2f}"
                            for x in peak_times
                        ]
                    ),
                "plot":
                    str(
                        output_path
                    )
            }
        )

    except Exception as e:

        print(
            "\nERROR:",
            path.name,
            e
        )


# ============================================================
# SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    summary_rows
)

summary_file = (
    OUTPUT_ROOT
    / "lungbeat_segmentation_diagnostic.csv"
)

summary_df.to_csv(
    summary_file,
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n")
print("=" * 75)
print("DIAGNOSTIC COMPLETED")
print("=" * 75)

print(
    "\nDiagnostic CSV:"
)

print(
    summary_file
)

print(
    "\nDiagnostic plots:"
)

print(
    OUTPUT_ROOT
)

print(
    "\nIMPORTANT:"
)

print(
    "These are candidate respiratory-cycle markers only."
)

print(
    "They are NOT yet the final LungBeat segmentation."
)

print(
    "Do not train models or generate final features yet."
)