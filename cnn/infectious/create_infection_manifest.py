import os
import pandas as pd

# ============================================================
# PATHS
# ============================================================

HEALTHY_DIR = r"D:\infectious\pneumonia\Normal_LungSound"
PNEUMONIA_DIR = r"D:\infectious\pneumonia\pneumonia3_clean"
COVID_DIR = r"D:\infectious\CoronaHack-Respiratory-Sound-Dataset"

OUTPUT = r"D:\infectious\infection_manifest.csv"


# ============================================================
# FUNCTION TO COLLECT WAV FILES
# ============================================================

def collect_wavs(folder, disease, label):
    records = []

    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(".wav"):
                records.append({
                    "file_path": os.path.join(root, file),
                    "disease": disease,
                    "label": label
                })

    return records


# ============================================================
# COLLECT DATA
# ============================================================

records = []

# Healthy
records.extend(
    collect_wavs(
        HEALTHY_DIR,
        "Healthy",
        0
    )
)

# Pneumonia
records.extend(
    collect_wavs(
        PNEUMONIA_DIR,
        "Pneumonia",
        1
    )
)

# COVID-19
records.extend(
    collect_wavs(
        COVID_DIR,
        "COVID-19",
        2
    )
)


# ============================================================
# CREATE MANIFEST
# ============================================================

df = pd.DataFrame(records)

print("\n========================================")
print("INFECTIOUS DISEASE DATASET")
print("========================================")

print("\nTotal WAV files:", len(df))

print("\nClass distribution:")
print(df["disease"].value_counts())

print("\nDetailed distribution:")
print(
    df.groupby(["disease", "label"])
      .size()
      .reset_index(name="WAV_files")
      .to_string(index=False)
)

print("\nFirst 10 records:")
print(df.head(10).to_string(index=False))


# ============================================================
# SAVE
# ============================================================

df.to_csv(OUTPUT, index=False)

print("\n========================================")
print("Manifest saved:")
print(OUTPUT)
print("========================================")