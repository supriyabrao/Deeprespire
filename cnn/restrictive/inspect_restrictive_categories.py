from pathlib import Path
import re
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

AUDIO_ROOT = Path(
    r"C:\Users\supri\Desktop\restrictive\lung_fibrosis"
)

OUTPUT_DIR = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
    r"\datasets\restrictive\manifests"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("=" * 75)
print("RESTRICTIVE DATASET - COMPLETE CATEGORY INSPECTION")
print("=" * 75)

print("\nRoot:")
print(AUDIO_ROOT)

if not AUDIO_ROOT.exists():
    raise FileNotFoundError(
        f"Root directory not found:\n{AUDIO_ROOT}"
    )


# ============================================================
# FIND ALL WAV FILES RECURSIVELY
# ============================================================

wav_files = sorted(
    AUDIO_ROOT.rglob("*.wav")
)

print(
    "\nTotal WAV files found recursively:",
    len(wav_files)
)


# ============================================================
# PARSE FILENAME
# ============================================================

def parse_filename(path):

    filename = path.name
    stem = path.stem

    # Example:
    # BP105_Lung Fibrosis,Crep,A U R,44,M
    # BP71_N,N,P R U,36,M

    match = re.match(
        r"^(BP|DP|EP)(\d+)_(.*)$",
        stem,
        re.IGNORECASE
    )

    if not match:
        return {
            "filename": filename,
            "folder": path.parent.name,
            "recording_prefix": None,
            "subject_id": None,
            "diagnosis": None,
            "sound_type": None,
            "location": None,
            "age": None,
            "gender": None,
            "audio_path": str(path.resolve()),
            "parse_status": "FAILED"
        }

    prefix = match.group(1).upper()

    patient_number = int(
        match.group(2)
    )

    remainder = match.group(3)

    parts = [
        x.strip()
        for x in remainder.split(",")
    ]

    diagnosis = (
        parts[0]
        if len(parts) > 0
        else None
    )

    sound_type = (
        parts[1]
        if len(parts) > 1
        else None
    )

    location = (
        parts[2]
        if len(parts) > 2
        else None
    )

    age = (
        parts[3]
        if len(parts) > 3
        else None
    )

    gender = (
        parts[4]
        if len(parts) > 4
        else None
    )

    return {
        "filename": filename,
        "folder": path.parent.name,
        "recording_prefix": prefix,
        "subject_id": str(patient_number),
        "diagnosis": diagnosis,
        "sound_type": sound_type,
        "location": location,
        "age": age,
        "gender": gender,
        "audio_path": str(path.resolve()),
        "parse_status": "OK"
    }


# ============================================================
# CREATE DATAFRAME
# ============================================================

rows = [
    parse_filename(path)
    for path in wav_files
]

df = pd.DataFrame(rows)


# ============================================================
# FOLDER SUMMARY
# ============================================================

print("\n")
print("=" * 75)
print("FOLDER SUMMARY")
print("=" * 75)

folder_summary = (
    df.groupby("folder")
    .agg(
        wav_files=("filename", "count"),
        subjects=("subject_id", "nunique")
    )
    .sort_values(
        "wav_files",
        ascending=False
    )
)

print(folder_summary.to_string())


# ============================================================
# DIAGNOSIS SUMMARY
# ============================================================

print("\n")
print("=" * 75)
print("DIAGNOSIS SUMMARY")
print("=" * 75)

diagnosis_summary = (
    df.groupby("diagnosis")
    .agg(
        wav_files=("filename", "count"),
        subjects=("subject_id", "nunique")
    )
    .sort_values(
        "wav_files",
        ascending=False
    )
)

print(
    diagnosis_summary.to_string()
)


# ============================================================
# FOLDER + DIAGNOSIS
# ============================================================

print("\n")
print("=" * 75)
print("FOLDER + DIAGNOSIS SUMMARY")
print("=" * 75)

folder_diagnosis = (
    df.groupby(
        ["folder", "diagnosis"]
    )
    .agg(
        wav_files=("filename", "count"),
        subjects=("subject_id", "nunique")
    )
    .reset_index()
)

print(
    folder_diagnosis.to_string(
        index=False
    )
)


# ============================================================
# CANDIDATE RESTRICTIVE CATEGORIES
# ============================================================

candidate_words = [
    "fibrosis",
    "fibrotic",
    "pneumosclerosis",
    "sarcoidosis",
    "scoliosis",
    "pleural"
]

candidate_mask = (
    df["diagnosis"]
    .fillna("")
    .str.lower()
    .apply(
        lambda x:
        any(
            word in x
            for word in candidate_words
        )
    )
)

candidate_df = df[
    candidate_mask
].copy()


print("\n")
print("=" * 75)
print("POTENTIAL RESTRICTIVE-RELEVANT RECORDINGS")
print("=" * 75)

if candidate_df.empty:

    print("No candidate categories found.")

else:

    candidate_summary = (
        candidate_df.groupby(
            "diagnosis"
        )
        .agg(
            wav_files=("filename", "count"),
            subjects=("subject_id", "nunique")
        )
        .sort_values(
            "wav_files",
            ascending=False
        )
    )

    print(
        candidate_summary.to_string()
    )


# ============================================================
# SUBJECT-LEVEL CANDIDATES
# ============================================================

print("\n")
print("=" * 75)
print("CANDIDATE SUBJECTS")
print("=" * 75)

if not candidate_df.empty:

    candidate_subjects = (
        candidate_df[
            [
                "subject_id",
                "diagnosis",
                "folder"
            ]
        ]
        .drop_duplicates()
        .sort_values(
            ["diagnosis", "subject_id"]
        )
    )

    print(
        candidate_subjects.to_string(
            index=False
        )
    )


# ============================================================
# BP / DP / EP COMPLETENESS
# ============================================================

print("\n")
print("=" * 75)
print("BP / DP / EP COMPLETENESS")
print("=" * 75)

if not candidate_df.empty:

    completeness = (
        candidate_df
        .groupby("subject_id")
        ["recording_prefix"]
        .nunique()
    )

    print(
        "Subjects with 3 recording types:",
        (completeness == 3).sum()
    )

    print(
        "Subjects with fewer than 3:",
        (completeness < 3).sum()
    )

    incomplete = completeness[
        completeness < 3
    ]

    if not incomplete.empty:

        print("\nIncomplete subjects:")

        print(
            incomplete.to_string()
        )


# ============================================================
# PARSING FAILURES
# ============================================================

print("\n")
print("=" * 75)
print("PARSING VALIDATION")
print("=" * 75)

failed = df[
    df["parse_status"] != "OK"
]

print(
    "Parsing failures:",
    len(failed)
)

if not failed.empty:

    print(
        failed[
            [
                "filename",
                "folder"
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# SUBJECT/DX CONSISTENCY
# ============================================================

print("\n")
print("=" * 75)
print("SUBJECT DIAGNOSIS CONSISTENCY")
print("=" * 75)

subject_diagnosis_counts = (
    df.groupby("subject_id")
    ["diagnosis"]
    .nunique()
)

mixed_subjects = (
    subject_diagnosis_counts[
        subject_diagnosis_counts > 1
    ]
)

print(
    "Subjects with multiple diagnoses:",
    len(mixed_subjects)
)

if not mixed_subjects.empty:

    print(
        mixed_subjects.to_string()
    )


# ============================================================
# SAVE COMPLETE INVENTORY
# ============================================================

inventory_file = (
    OUTPUT_DIR
    / "restrictive_complete_audio_inventory.csv"
)

df.to_csv(
    inventory_file,
    index=False
)


# ============================================================
# SAVE CATEGORY SUMMARY
# ============================================================

category_file = (
    OUTPUT_DIR
    / "restrictive_category_summary.csv"
)

folder_diagnosis.to_csv(
    category_file,
    index=False
)


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 75)
print("INSPECTION COMPLETED")
print("=" * 75)

print("\nComplete inventory:")
print(inventory_file)

print("\nCategory summary:")
print(category_file)

print("\nIMPORTANT:")
print(
    "No categories have been automatically classified "
    "as Restrictive."
)

print(
    "The output must be reviewed before creating "
    "the final Restrictive dataset."
)