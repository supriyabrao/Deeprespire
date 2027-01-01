from pathlib import Path
import re
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

AUDIO_ROOT = Path(
    r"C:\Users\supri\Desktop\restrictive\lung_fibrosis\Audio Files"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "restrictive"
    / "manifests"
)

MANIFEST_FILE = (
    OUTPUT_ROOT
    / "restrictive_audio_manifest.csv"
)

SUBJECT_FILE = (
    OUTPUT_ROOT
    / "restrictive_subject_summary.csv"
)

SUMMARY_FILE = (
    OUTPUT_ROOT
    / "restrictive_dataset_summary.txt"
)


# ============================================================
# CHECK AUDIO DIRECTORY
# ============================================================

if not AUDIO_ROOT.exists():
    raise FileNotFoundError(
        f"\nAudio directory not found:\n{AUDIO_ROOT}"
    )

print("=" * 70)
print("RESTRICTIVE LUNG FIBROSIS DATASET")
print("MANIFEST PREPARATION")
print("=" * 70)

print("\nProject Root:")
print(PROJECT_ROOT)

print("\nAudio Root:")
print(AUDIO_ROOT)

# ============================================================
# FIND WAV FILES
# ============================================================

wav_files = sorted(
    AUDIO_ROOT.glob("*.wav")
)

print("\nWAV files found:", len(wav_files))

if len(wav_files) == 0:
    raise RuntimeError(
        "No WAV files found in Audio Files folder."
    )


# ============================================================
# PARSE FILE NAMES
# ============================================================

def parse_wav(filename):

    name = Path(filename).name

    stem = Path(name).stem

    # Expected:
    #
    # BP71_N,N,P R U,36,M
    # BP105_Lung Fibrosis,Crep,A U R,44,M

    match = re.match(
        r"^(BP|DP|EP)(\d+)_(.*)$",
        stem,
        re.IGNORECASE
    )

    if not match:
        return None

    prefix = match.group(1).upper()

    patient_number = int(
        match.group(2)
    )

    remainder = match.group(3)

    recording_id = (
        f"{prefix}{patient_number}"
    )

    subject_id = str(
        patient_number
    )

    parts = [
        x.strip()
        for x in remainder.split(",")
    ]

    if len(parts) < 5:
        return None

    diagnosis = parts[0]
    sound_type = parts[1]
    location = parts[2]
    age = parts[3]
    gender = parts[4]

    diagnosis_lower = (
        diagnosis.lower().strip()
    )

    # --------------------------------------------------------
    # TARGET
    # --------------------------------------------------------

    if diagnosis_lower == "n":

        target = "Normal"

    elif "lung fibrosis" in diagnosis_lower:

        target = "Fibrosis"

    else:

        target = None

    return {
        "recording_id": recording_id,
        "subject_id": subject_id,
        "recording_prefix": prefix,
        "patient_number": patient_number,
        "diagnosis": diagnosis,
        "sound_type": sound_type,
        "location": location,
        "age": age,
        "gender": gender,
        "target": target,
        "audio_path": str(
        (AUDIO_ROOT / filename).resolve()
)
    }


# ============================================================
# CREATE DATAFRAME
# ============================================================

rows = []

excluded = []

parse_failed = []

for wav in wav_files:

    metadata = parse_wav(wav.name)

    if metadata is None:

        parse_failed.append(
            wav.name
        )

        continue

    if metadata["target"] is None:

        excluded.append(
            {
                "filename": wav.name,
                "diagnosis":
                    metadata["diagnosis"]
            }
        )

        continue

    rows.append(metadata)


df = pd.DataFrame(rows)


if df.empty:

    raise RuntimeError(
        "No Normal/Fibrosis recordings were identified."
    )


# ============================================================
# SORT
# ============================================================

df = df.sort_values(
    [
        "patient_number",
        "recording_prefix"
    ]
).reset_index(drop=True)


# ============================================================
# SUBJECT SUMMARY
# ============================================================

subject_rows = []

for subject_id, group in df.groupby(
    "subject_id",
    sort=True
):

    targets = (
        group["target"]
        .unique()
        .tolist()
    )

    diagnoses = (
        group["diagnosis"]
        .unique()
        .tolist()
    )

    subject_rows.append(
        {
            "subject_id": subject_id,

            "target":
                "|".join(targets),

            "diagnoses":
                " | ".join(
                    diagnoses
                ),

            "recording_count":
                group[
                    "recording_id"
                ].nunique(),

            "wav_count":
                len(group),

            "recording_types":
                "|".join(
                    sorted(
                        group[
                            "recording_prefix"
                        ].unique()
                    )
                ),

            "age":
                "|".join(
                    sorted(
                        group[
                            "age"
                        ].astype(str)
                        .unique()
                    )
                ),

            "gender":
                "|".join(
                    sorted(
                        group[
                            "gender"
                        ].astype(str)
                        .unique()
                    )
                )
        }
    )


subject_df = pd.DataFrame(
    subject_rows
)


# ============================================================
# VALIDATION
# ============================================================

print("\n")
print("=" * 70)
print("DATASET VALIDATION")
print("=" * 70)

print(
    "\nIncluded WAV files:",
    len(df)
)

print(
    "Included subjects:",
    subject_df["subject_id"].nunique()
)


print("\nSubject distribution:")

print(
    subject_df[
        "target"
    ].value_counts()
)


print("\nRecording distribution:")

print(
    df[
        "target"
    ].value_counts()
)


print("\nRecording prefix distribution:")

print(
    df[
        "recording_prefix"
    ].value_counts()
)


# ============================================================
# SUBJECT LISTS
# ============================================================

normal_subjects = (
    subject_df[
        subject_df["target"]
        == "Normal"
    ]["subject_id"]
    .tolist()
)

fibrosis_subjects = (
    subject_df[
        subject_df["target"]
        == "Fibrosis"
    ]["subject_id"]
    .tolist()
)


print("\nNormal subjects:")

print(
    ", ".join(
        sorted(
            normal_subjects,
            key=lambda x: int(x)
        )
    )
)


print("\nFibrosis subjects:")

print(
    ", ".join(
        sorted(
            fibrosis_subjects,
            key=lambda x: int(x)
        )
    )
)


# ============================================================
# LABEL CONSISTENCY
# ============================================================

mixed = (
    subject_df
    .groupby("subject_id")
    ["target"]
    .nunique()
)

mixed = mixed[
    mixed > 1
]


print(
    "\nSubjects with mixed target labels:",
    len(mixed)
)


# ============================================================
# DUPLICATES
# ============================================================

duplicate_recording_ids = (
    df["recording_id"]
    .duplicated()
    .sum()
)

duplicate_paths = (
    df["audio_path"]
    .duplicated()
    .sum()
)


print(
    "Duplicate recording IDs:",
    duplicate_recording_ids
)

print(
    "Duplicate audio paths:",
    duplicate_paths
)


# ============================================================
# FILE EXISTENCE
# ============================================================

missing = []

for path in df["audio_path"]:

    if not Path(path).exists():

        missing.append(path)


print(
    "Missing WAV files:",
    len(missing)
)


# ============================================================
# BP / DP / EP COMPLETENESS
# ============================================================

print("\nRecording completeness:")

completeness = (
    df.groupby("subject_id")
    ["recording_prefix"]
    .nunique()
)

print(
    completeness
    .value_counts()
    .sort_index()
)


incomplete = completeness[
    completeness < 3
]

print(
    "\nSubjects without all BP/DP/EP:",
    len(incomplete)
)


if len(incomplete) > 0:

    print(
        incomplete
        .to_string()
    )


# ============================================================
# EXCLUDED DISEASES
# ============================================================

print(
    "\nExcluded recordings:",
    len(excluded)
)

if excluded:

    excluded_df = pd.DataFrame(
        excluded
    )

    print(
        excluded_df[
            "diagnosis"
        ].value_counts()
    )


# ============================================================
# PARSE FAILURES
# ============================================================

print(
    "\nFilename parsing failures:",
    len(parse_failed)
)

if parse_failed:

    for filename in parse_failed:

        print(
            "  ",
            filename
        )


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# SAVE MANIFEST
# ============================================================

df.to_csv(
    MANIFEST_FILE,
    index=False
)

subject_df.to_csv(
    SUBJECT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

summary = []

summary.append(
    "RESTRICTIVE LUNG FIBROSIS DATASET SUMMARY"
)

summary.append(
    "=" * 60
)

summary.append(
    f"Audio root: {AUDIO_ROOT}"
)

summary.append(
    f"Included WAV files: {len(df)}"
)

summary.append(
    f"Included subjects: "
    f"{subject_df['subject_id'].nunique()}"
)

summary.append("")

summary.append(
    f"Normal subjects: "
    f"{len(normal_subjects)}"
)

summary.append(
    f"Fibrosis subjects: "
    f"{len(fibrosis_subjects)}"
)

summary.append("")

summary.append(
    "IMPORTANT:"
)

summary.append(
    "Only Normal and Lung Fibrosis recordings "
    "are included."
)

summary.append(
    "Other diagnoses are excluded."
)

summary.append(
    "Subject identity will be preserved during "
    "train/validation/test splitting."
)

summary.append(
    "No test data will be used during model training."
)

SUMMARY_FILE.write_text(
    "\n".join(summary),
    encoding="utf-8"
)


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 70)
print("MANIFEST CREATED SUCCESSFULLY")
print("=" * 70)

print("\nManifest:")
print(MANIFEST_FILE)

print("\nSubject summary:")
print(SUBJECT_FILE)

print("\nSummary:")
print(SUMMARY_FILE)

print("\nNext step:")
print(
    "Paste the complete output here before we split the dataset."
)