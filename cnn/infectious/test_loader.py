import numpy as np
import pandas as pd
import os

# ============================================================
# PATHS
# ============================================================

TRAIN = r"D:\infectious\train_manifest.csv"
VAL   = r"D:\infectious\val_manifest.csv"
TEST  = r"D:\infectious\test_manifest.csv"


# ============================================================
# FUNCTION
# ============================================================

def check_dataset(path, name):

    df = pd.read_csv(path)

    print(f"\n========== {name} ==========")
    print("Recordings:", len(df))
    print("Subjects:", df["subject_id"].nunique())

    print("\nClasses:")
    print(df["disease"].value_counts())

    shapes = {}
    missing = 0
    invalid = 0

    for spec_path in df["spectrogram_path"]:

        if not os.path.exists(spec_path):
            missing += 1
            continue

        try:
            x = np.load(spec_path)

            shapes[str(x.shape)] = shapes.get(
                str(x.shape), 0
            ) + 1

            if not np.isfinite(x).all():
                invalid += 1

        except Exception:
            invalid += 1

    print("\nSpectrogram shapes:")
    for shape, count in shapes.items():
        print(shape, ":", count)

    print("\nMissing spectrograms:", missing)
    print("Invalid spectrograms:", invalid)

    return df


# ============================================================
# CHECK ALL DATASETS
# ============================================================

train_df = check_dataset(TRAIN, "TRAIN")
val_df   = check_dataset(VAL, "VALIDATION")
test_df  = check_dataset(TEST, "TEST")


print("\n========================================")
print("DATASET CHECK COMPLETE")
print("========================================")