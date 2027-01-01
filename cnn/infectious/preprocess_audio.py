import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt

# ============================================================
# PATHS
# ============================================================

MANIFEST = r"D:\infectious\infection_manifest.csv"

OUTPUT_DIR = r"D:\infectious\infectious_spectrograms"

# ============================================================
# AUDIO PARAMETERS
# ============================================================

SAMPLE_RATE = 16000

# Use 10 seconds as the standard input length
DURATION = 10

TARGET_SAMPLES = SAMPLE_RATE * DURATION

# Mel spectrogram parameters
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 256

# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

classes = {
    0: "Healthy",
    1: "Pneumonia",
    2: "COVID-19"
}

for label, name in classes.items():
    os.makedirs(
        os.path.join(OUTPUT_DIR, name),
        exist_ok=True
    )

# ============================================================
# LOAD MANIFEST
# ============================================================

df = pd.read_csv(MANIFEST)

print("\n========================================")
print("INFECTIOUS AUDIO PREPROCESSING")
print("========================================")

print("Total files:", len(df))

# ============================================================
# PROCESS AUDIO
# ============================================================

processed = 0
failed = 0

for index, row in df.iterrows():

    audio_path = row["file_path"]
    label = int(row["label"])
    disease = row["disease"]

    try:

        # ----------------------------------------------------
        # LOAD AUDIO
        # ----------------------------------------------------

        audio, sr = librosa.load(
            audio_path,
            sr=SAMPLE_RATE,
            mono=True
        )

        # ----------------------------------------------------
        # NORMALIZE
        # ----------------------------------------------------

        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))

        # ----------------------------------------------------
        # FIX LENGTH
        # ----------------------------------------------------

        if len(audio) < TARGET_SAMPLES:

            audio = np.pad(
                audio,
                (0, TARGET_SAMPLES - len(audio)),
                mode="constant"
            )

        else:

            audio = audio[:TARGET_SAMPLES]

        # ----------------------------------------------------
        # LOG-MEL SPECTROGRAM
        # ----------------------------------------------------

        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            fmin=20,
            fmax=8000
        )

        log_mel = librosa.power_to_db(
            mel,
            ref=np.max
        )

        # ----------------------------------------------------
        # NORMALIZE SPECTROGRAM
        # ----------------------------------------------------

        log_mel = (
            log_mel - log_mel.min()
        ) / (
            log_mel.max() - log_mel.min() + 1e-8
        )

        # ----------------------------------------------------
        # SAVE AS NUMPY
        # ----------------------------------------------------

        output_name = f"{index:06d}.npy"

        output_path = os.path.join(
            OUTPUT_DIR,
            disease,
            output_name
        )

        np.save(output_path, log_mel.astype(np.float32))

        processed += 1

        # Progress
        if processed % 500 == 0:
            print(
                f"Processed: {processed}/{len(df)}"
            )

    except Exception as e:

        failed += 1

        print(
            f"\nERROR: {audio_path}"
        )
        print(e)


# ============================================================
# SUMMARY
# ============================================================

print("\n========================================")
print("PREPROCESSING COMPLETE")
print("========================================")

print("Processed:", processed)
print("Failed:", failed)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nSpectrogram shape:")
print(f"({N_MELS}, approximately 626 frames)")