import os
import pandas as pd

# ============================================================
# PATHS
# ============================================================

MANIFEST = r"D:\infectious\infection_manifest.csv"
SPECTROGRAM_DIR = r"D:\infectious\infectious_spectrograms"

OUTPUT = r"D:\infectious\infectious_final_manifest.csv"


# ============================================================
# LOAD ORIGINAL MANIFEST
# ============================================================

df = pd.read_csv(MANIFEST)

records = []

for index, row in df.iterrows():

    audio_path = row["file_path"]
    disease = row["disease"]
    label = int(row["label"])

    # Spectrogram generated using original dataframe index
    spec_path = os.path.join(
        SPECTROGRAM_DIR,
        disease,
        f"{index:06d}.npy"
    )

    # Keep ONLY successfully processed files
    if not os.path.exists(spec_path):
        continue

    # ========================================================
    # SUBJECT ID
    # ========================================================

    if disease == "COVID-19":

        # COVID path structure:
        # ...\DATE\USER_ID\audio_type.wav
        parts = os.path.normpath(audio_path).split(os.sep)

        # USER_ID is the folder immediately before the WAV filename
        subject_id = parts[-2]

    else:

        # Healthy/Pneumonia recordings do not currently have
        # reliable participant IDs in the path.
        # Treat each recording as an individual subject to
        # prevent accidental grouping.
        subject_id = f"{disease}_{index}"

    # ========================================================
    # AUDIO TYPE
    # ========================================================

    audio_type = os.path.splitext(
        os.path.basename(audio_path)
    )[0]

    records.append({
        "audio_path": audio_path,
        "spectrogram_path": spec_path,
        "subject_id": subject_id,
        "audio_type": audio_type,
        "disease": disease,
        "label": label
    })


# ============================================================
# FINAL DATAFRAME
# ============================================================

final_df = pd.DataFrame(records)

print("\n========================================")
print("FINAL INFECTIOUS MANIFEST")
print("========================================")

print("\nOriginal recordings:", len(df))
print("Successfully processed:", len(final_df))
print("Failed/removed:", len(df) - len(final_df))

print("\nClass distribution:")
print(final_df["disease"].value_counts())

print("\nSubject distribution:")
print(
    final_df.groupby("disease")["subject_id"]
    .nunique()
)

print("\nAudio-type distribution:")
print(
    final_df.groupby(["disease", "audio_type"])
    .size()
    .to_string()
)

# ============================================================
# SAVE
# ============================================================

final_df.to_csv(
    OUTPUT,
    index=False
)

print("\n========================================")
print("Saved:")
print(OUTPUT)
print("========================================")