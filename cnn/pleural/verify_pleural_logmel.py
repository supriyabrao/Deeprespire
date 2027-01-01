import os
import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"

PLEURAL_DATASET = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "pleural"
)

FEATURE_ROOT = os.path.join(
    PLEURAL_DATASET,
    "logmel_features"
)


# ============================================================
# EXPECTED CONFIGURATION
# ============================================================

EXPECTED_SHAPE = (
    128,
    63
)

EXPECTED_SAMPLE_RATE = 16000
EXPECTED_N_MELS = 128
EXPECTED_N_FFT = 1024
EXPECTED_HOP_LENGTH = 512


# ============================================================
# MANIFESTS
# ============================================================

MANIFESTS = {

    "train":
        os.path.join(
            PLEURAL_DATASET,
            "train_logmel_manifest.csv"
        ),

    "validation":
        os.path.join(
            PLEURAL_DATASET,
            "validation_logmel_manifest.csv"
        ),

    "test":
        os.path.join(
            PLEURAL_DATASET,
            "test_logmel_manifest.csv"
        )
}


# ============================================================
# VERIFY ONE FEATURE FILE
# ============================================================

def verify_feature_file(
    feature_path
):

    result = {
        "exists": False,
        "shape_valid": False,
        "finite": False,
        "nonempty": False,
        "min": None,
        "max": None,
        "mean": None,
        "std": None
    }


    # --------------------------------------------------------
    # Existence
    # --------------------------------------------------------

    if not os.path.isfile(
        feature_path
    ):

        return result


    result["exists"] = True


    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    try:

        feature = np.load(
            feature_path
        )

    except Exception:

        return result


    # --------------------------------------------------------
    # Shape
    # --------------------------------------------------------

    if feature.shape == EXPECTED_SHAPE:

        result["shape_valid"] = True


    # --------------------------------------------------------
    # Non-empty
    # --------------------------------------------------------

    if feature.size > 0:

        result["nonempty"] = True


    # --------------------------------------------------------
    # Finite values
    # --------------------------------------------------------

    if np.all(
        np.isfinite(feature)
    ):

        result["finite"] = True


    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    if feature.size > 0:

        result["min"] = float(
            np.min(feature)
        )

        result["max"] = float(
            np.max(feature)
        )

        result["mean"] = float(
            np.mean(feature)
        )

        result["std"] = float(
            np.std(feature)
        )


    return result


# ============================================================
# VERIFY ONE SPLIT
# ============================================================

def verify_split(
    split_name,
    manifest_path
):

    print()
    print("=" * 70)
    print(
        f"VERIFYING {split_name.upper()}"
    )
    print("=" * 70)


    # --------------------------------------------------------
    # Check manifest
    # --------------------------------------------------------

    if not os.path.isfile(
        manifest_path
    ):

        raise FileNotFoundError(
            "Manifest not found:\n"
            + manifest_path
        )


    df = pd.read_csv(
        manifest_path
    )


    print()
    print(
        "Manifest samples :",
        len(df)
    )


    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    required_columns = [

        "segment_path",
        "feature_path",
        "target",
        "split"

    ]


    missing_columns = [

        col

        for col in required_columns

        if col not in df.columns

    ]


    if missing_columns:

        raise ValueError(
            "Missing columns:\n"
            + str(missing_columns)
        )


    # --------------------------------------------------------
    # Class distribution
    # --------------------------------------------------------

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
    # Verify split column
    # --------------------------------------------------------

    wrong_split = df[
        df["split"].astype(str)
        !=
        split_name
    ]


    print()
    print(
        "Wrong split labels :",
        len(wrong_split)
    )


    # --------------------------------------------------------
    # Counters
    # --------------------------------------------------------

    total = len(df)

    exists = 0

    shape_valid = 0

    finite = 0

    nonempty = 0

    valid_all = 0

    invalid_rows = []


    # ========================================================
    # VERIFY EVERY FEATURE
    # ========================================================

    for index, row in df.iterrows():

        relative_feature_path = str(
            row[
                "feature_path"
            ]
        ).strip()


        feature_path = os.path.join(
            FEATURE_ROOT,
            relative_feature_path
        )


        result = verify_feature_file(
            feature_path
        )


        if result["exists"]:

            exists += 1


        if result["shape_valid"]:

            shape_valid += 1


        if result["finite"]:

            finite += 1


        if result["nonempty"]:

            nonempty += 1


        is_valid = (

            result["exists"]

            and

            result["shape_valid"]

            and

            result["finite"]

            and

            result["nonempty"]

        )


        if is_valid:

            valid_all += 1

        else:

            invalid_rows.append({

                "index":
                    index,

                "feature_path":
                    relative_feature_path,

                "exists":
                    result["exists"],

                "shape_valid":
                    result["shape_valid"],

                "finite":
                    result["finite"],

                "nonempty":
                    result["nonempty"],

                "target":
                    row.get(
                        "target",
                        ""
                    )
            })


        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if (
            (index + 1) % 250
            == 0
        ):

            print(
                f"Checked "
                f"{index + 1}/"
                f"{total}"
            )


    # ========================================================
    # REPORT
    # ========================================================

    print()
    print(
        "Total features     :",
        total
    )

    print(
        "Files existing     :",
        exists
    )

    print(
        "Correct shape      :",
        shape_valid
    )

    print(
        "Finite values      :",
        finite
    )

    print(
        "Non-empty          :",
        nonempty
    )

    print(
        "Fully valid        :",
        valid_all
    )


    # --------------------------------------------------------
    # Save invalid records
    # --------------------------------------------------------

    invalid_df = pd.DataFrame(
        invalid_rows
    )


    invalid_path = os.path.join(
        PLEURAL_DATASET,
        f"{split_name}_invalid_features.csv"
    )


    invalid_df.to_csv(
        invalid_path,
        index=False
    )


    print()
    print(
        "Invalid-feature report:"
    )

    print(
        invalid_path
    )


    # ========================================================
    # SAMPLE FEATURE STATISTICS
    # ========================================================

    sample_statistics = []


    sample_count = min(
        10,
        total
    )


    print()
    print(
        f"Checking first {sample_count} "
        f"feature statistics:"
    )


    for i in range(
        sample_count
    ):

        row = df.iloc[i]


        relative_path = str(
            row[
                "feature_path"
            ]
        ).strip()


        path = os.path.join(
            FEATURE_ROOT,
            relative_path
        )


        if not os.path.isfile(
            path
        ):

            continue


        feature = np.load(
            path
        )


        sample_statistics.append({

            "file":
                relative_path,

            "shape":
                str(
                    feature.shape
                ),

            "min":
                float(
                    np.min(feature)
                ),

            "max":
                float(
                    np.max(feature)
                ),

            "mean":
                float(
                    np.mean(feature)
                ),

            "std":
                float(
                    np.std(feature)
                )

        })


    sample_df = pd.DataFrame(
        sample_statistics
    )


    sample_path = os.path.join(
        PLEURAL_DATASET,
        f"{split_name}_feature_samples.csv"
    )


    sample_df.to_csv(
        sample_path,
        index=False
    )


    print(
        sample_df.to_string(
            index=False
        )
    )


    print()
    print(
        "Sample statistics saved:"
    )

    print(
        sample_path
    )


    return {

        "split":
            split_name,

        "manifest_samples":
            total,

        "files_existing":
            exists,

        "correct_shape":
            shape_valid,

        "finite":
            finite,

        "nonempty":
            nonempty,

        "fully_valid":
            valid_all,

        "invalid":
            total - valid_all,

        "wrong_split":
            len(wrong_split)

    }


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("PLEURAL LOG-MEL FEATURE VERIFICATION")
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
        "Feature Root :",
        FEATURE_ROOT
    )


    print()
    print(
        "Expected Feature Shape :",
        EXPECTED_SHAPE
    )

    print(
        "Expected Sample Rate   :",
        EXPECTED_SAMPLE_RATE
    )

    print(
        "Expected N_MELS        :",
        EXPECTED_N_MELS
    )

    print(
        "Expected N_FFT         :",
        EXPECTED_N_FFT
    )

    print(
        "Expected HOP_LENGTH    :",
        EXPECTED_HOP_LENGTH
    )


    # ========================================================
    # FEATURE ROOT CHECK
    # ========================================================

    print()
    print(
        "Feature root exists :",
        os.path.isdir(
            FEATURE_ROOT
        )
    )


    if not os.path.isdir(
        FEATURE_ROOT
    ):

        raise FileNotFoundError(
            "Feature directory not found:\n"
            + FEATURE_ROOT
        )


    # ========================================================
    # VERIFY ALL SPLITS
    # ========================================================

    summaries = []


    for split_name, manifest_path in MANIFESTS.items():

        result = verify_split(
            split_name,
            manifest_path
        )


        summaries.append(
            result
        )


    # ========================================================
    # SUMMARY
    # ========================================================

    summary_df = pd.DataFrame(
        summaries
    )


    summary_path = os.path.join(
        PLEURAL_DATASET,
        "logmel_verification_summary.csv"
    )


    summary_df.to_csv(
        summary_path,
        index=False
    )


    # ========================================================
    # TOTALS
    # ========================================================

    total_manifest = int(
        summary_df[
            "manifest_samples"
        ].sum()
    )


    total_existing = int(
        summary_df[
            "files_existing"
        ].sum()
    )


    total_shape = int(
        summary_df[
            "correct_shape"
        ].sum()
    )


    total_finite = int(
        summary_df[
            "finite"
        ].sum()
    )


    total_nonempty = int(
        summary_df[
            "nonempty"
        ].sum()
    )


    total_valid = int(
        summary_df[
            "fully_valid"
        ].sum()
    )


    total_invalid = int(
        summary_df[
            "invalid"
        ].sum()
    )


    total_wrong_split = int(
        summary_df[
            "wrong_split"
        ].sum()
    )


    # ========================================================
    # FINAL REPORT
    # ========================================================

    print()
    print("=" * 70)
    print("FINAL LOG-MEL VERIFICATION")
    print("=" * 70)


    print()
    print(
        summary_df.to_string(
            index=False
        )
    )


    print()
    print(
        "TOTAL MANIFEST FEATURES :",
        total_manifest
    )

    print(
        "TOTAL FILES EXISTING    :",
        total_existing
    )

    print(
        "TOTAL CORRECT SHAPE     :",
        total_shape
    )

    print(
        "TOTAL FINITE            :",
        total_finite
    )

    print(
        "TOTAL NON-EMPTY         :",
        total_nonempty
    )

    print(
        "TOTAL FULLY VALID       :",
        total_valid
    )

    print(
        "TOTAL INVALID           :",
        total_invalid
    )

    print(
        "WRONG SPLIT LABELS      :",
        total_wrong_split
    )


    print()
    print(
        "Verification summary:"
    )

    print(
        summary_path
    )


    # ========================================================
    # FINAL DECISION
    # ========================================================

    if (

        total_manifest == 2894

        and

        total_existing == 2894

        and

        total_shape == 2894

        and

        total_finite == 2894

        and

        total_nonempty == 2894

        and

        total_valid == 2894

        and

        total_invalid == 0

        and

        total_wrong_split == 0

    ):

        print()
        print("=" * 70)
        print(
            "VERIFICATION PASSED"
        )
        print("=" * 70)


        print()
        print(
            "ALL 2,894 FEATURES ARE VALID."
        )


        print(
            "ALL FEATURES HAVE SHAPE (128, 63)."
        )


        print(
            "NO NaN OR INF VALUES DETECTED."
        )


        print(
            "NO MISSING FEATURE FILES."
        )


        print(
            "NO WRONG SPLIT LABELS."
        )


        print()
        print(
            "READY FOR DATASET LOADER AND DL MODEL TRAINING."
        )


    else:

        print()
        print("=" * 70)
        print(
            "VERIFICATION FAILED"
        )
        print("=" * 70)


        print()
        print(
            "DO NOT START MODEL TRAINING."
        )


        print(
            "Review the invalid-feature reports."
        )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()