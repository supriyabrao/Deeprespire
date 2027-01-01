import os
import numpy as np
import pandas as pd

# ============================================================
# PATHS
# ============================================================

TRAIN_CSV = r"D:\infectious\train_manifest.csv"
VAL_CSV   = r"D:\infectious\val_manifest.csv"
TEST_CSV  = r"D:\infectious\test_manifest.csv"

OUTPUT_DIR = r"D:\infectious\svm"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(spec_path):

    x = np.load(spec_path).astype(np.float32)

    # Expected shape:
    # 128 x 626
    if x.ndim != 2:
        raise ValueError(
            f"Unexpected spectrogram shape: {x.shape}"
        )

    features = []

    # --------------------------------------------------------
    # 1. Mean across time
    # --------------------------------------------------------

    features.extend(
        np.mean(x, axis=1)
    )

    # --------------------------------------------------------
    # 2. Standard deviation across time
    # --------------------------------------------------------

    features.extend(
        np.std(x, axis=1)
    )

    # --------------------------------------------------------
    # 3. Minimum
    # --------------------------------------------------------

    features.extend(
        np.min(x, axis=1)
    )

    # --------------------------------------------------------
    # 4. Maximum
    # --------------------------------------------------------

    features.extend(
        np.max(x, axis=1)
    )

    # --------------------------------------------------------
    # 5. Median
    # --------------------------------------------------------

    features.extend(
        np.median(x, axis=1)
    )

    # --------------------------------------------------------
    # 6. First-order temporal difference
    # --------------------------------------------------------

    delta = np.diff(
        x,
        axis=1
    )

    features.extend(
        np.mean(delta, axis=1)
    )

    features.extend(
        np.std(delta, axis=1)
    )

    # --------------------------------------------------------
    # 7. Second-order temporal difference
    # --------------------------------------------------------

    delta2 = np.diff(
        delta,
        axis=1
    )

    features.extend(
        np.mean(delta2, axis=1)
    )

    features.extend(
        np.std(delta2, axis=1)
    )

    return np.array(
        features,
        dtype=np.float32
    )


# ============================================================
# PROCESS DATASET
# ============================================================

def process_dataset(csv_path, output_name):

    df = pd.read_csv(csv_path)

    print("\n========================================")
    print("PROCESSING:", output_name)
    print("========================================")

    print("Recordings:", len(df))

    feature_rows = []

    for i, row in df.iterrows():

        try:

            features = extract_features(
                row["spectrogram_path"]
            )

            record = {
                "subject_id": row["subject_id"],
                "disease": row["disease"],
                "label": int(row["label"])
            }

            # Add feature columns
            for j, value in enumerate(features):

                record[f"feature_{j}"] = value

            feature_rows.append(record)

        except Exception as e:

            print(
                f"ERROR at index {i}: {e}"
            )

    result = pd.DataFrame(
        feature_rows
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        output_name
    )

    result.to_csv(
        output_path,
        index=False
    )

    print("\nSuccessfully processed:", len(result))

    print(
        "Feature count:",
        len(
            [
                c for c in result.columns
                if c.startswith("feature_")
            ]
        )
    )

    print("\nClass distribution:")
    print(
        result["disease"].value_counts()
    )

    print("\nSaved:")
    print(output_path)

    return result


# ============================================================
# CREATE FEATURES
# ============================================================

train_features = process_dataset(
    TRAIN_CSV,
    "train_svm_features.csv"
)

val_features = process_dataset(
    VAL_CSV,
    "val_svm_features.csv"
)

test_features = process_dataset(
    TEST_CSV,
    "test_svm_features.csv"
)


# ============================================================
# FINAL CHECK
# ============================================================

print("\n========================================")
print("SVM FEATURE EXTRACTION COMPLETE")
print("========================================")

print(
    "Train:",
    train_features.shape
)

print(
    "Validation:",
    val_features.shape
)

print(
    "Test:",
    test_features.shape
)