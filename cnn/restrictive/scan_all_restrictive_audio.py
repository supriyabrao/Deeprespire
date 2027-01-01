from pathlib import Path
import pandas as pd
import re

# ============================================================
# CONFIG
# ============================================================

ROOT = Path(
    r"C:\Users\supri\Desktop\restrictive"
)

OUTPUT = Path(
    r"C:\Users\supri\Desktop\obstructive_a"
    r"\LungBeat_DLBEA\datasets\restrictive\manifests"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

print("=" * 80)
print("COMPLETE RESTRICTIVE AUDIO DATASET SCAN")
print("=" * 80)

print("\nRoot:")
print(ROOT)

if not ROOT.exists():
    raise FileNotFoundError(
        f"Directory not found:\n{ROOT}"
    )


# ============================================================
# FIND ALL WAV FILES
# ============================================================

wav_files = sorted(
    ROOT.rglob("*.wav")
)

print(
    "\nTotal WAV files:",
    len(wav_files)
)


# ============================================================
# BASIC FILE INVENTORY
# ============================================================

rows = []

for path in wav_files:

    rows.append(
        {
            "filename": path.name,
            "full_path": str(path.resolve()),
            "parent_folder": path.parent.name,
            "relative_path": str(
                path.relative_to(ROOT)
            )
        }
    )


df = pd.DataFrame(rows)


# ============================================================
# WAV DISTRIBUTION BY FOLDER
# ============================================================

print("\n")
print("=" * 80)
print("WAV FILES BY PARENT FOLDER")
print("=" * 80)

if not df.empty:

    folder_counts = (
        df["parent_folder"]
        .value_counts()
        .sort_index()
    )

    print(
        folder_counts.to_string()
    )


# ============================================================
# ALL DIRECTORIES CONTAINING WAV
# ============================================================

print("\n")
print("=" * 80)
print("DIRECTORIES CONTAINING WAV FILES")
print("=" * 80)

if not df.empty:

    directory_counts = (
        df.groupby("parent_folder")
        .size()
        .sort_values(
            ascending=False
        )
    )

    for folder, count in directory_counts.items():

        print(
            f"{folder:<40} {count:>5} WAV"
        )


# ============================================================
# FILE NAME PATTERN ANALYSIS
# ============================================================

def parse_name(filename):

    stem = Path(filename).stem

    match = re.match(
        r"^(BP|DP|EP)(\d+)_(.*)$",
        stem,
        re.IGNORECASE
    )

    if not match:
        return None

    prefix = match.group(1).upper()

    subject = match.group(2)

    remainder = match.group(3)

    parts = [
        x.strip()
        for x in remainder.split(",")
    ]

    diagnosis = (
        parts[0]
        if len(parts) >= 1
        else ""
    )

    return {
        "prefix": prefix,
        "subject": subject,
        "diagnosis": diagnosis
    }


if not df.empty:

    parsed = []

    for filename in df["filename"]:

        result = parse_name(
            filename
        )

        if result:

            parsed.append(
                result
            )

        else:

            parsed.append(
                {
                    "prefix": None,
                    "subject": None,
                    "diagnosis": None
                }
            )

    parsed_df = pd.DataFrame(
        parsed
    )

    df = pd.concat(
        [
            df.reset_index(drop=True),
            parsed_df
        ],
        axis=1
    )


# ============================================================
# DIAGNOSIS SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("DIAGNOSIS SUMMARY FROM ALL WAV FILES")
print("=" * 80)

if "diagnosis" in df.columns:

    diagnosis_summary = (
        df.groupby("diagnosis")
        .agg(
            wav_files=(
                "filename",
                "count"
            ),
            subjects=(
                "subject",
                "nunique"
            )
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
# POTENTIAL RESTRICTIVE CATEGORIES
# ============================================================

keywords = [
    "fibrosis",
    "fibrotic",
    "pneumosclerosis",
    "sarcoidosis",
    "scoliosis",
    "pleural",
    "effusion"
]

if "diagnosis" in df.columns:

    mask = (
        df["diagnosis"]
        .fillna("")
        .str.lower()
        .apply(
            lambda x:
            any(
                k in x
                for k in keywords
            )
        )
    )

    candidates = df[
        mask
    ]

else:

    candidates = pd.DataFrame()


print("\n")
print("=" * 80)
print("POTENTIAL RESTRICTIVE-RELEVANT WAV FILES")
print("=" * 80)

if candidates.empty:

    print(
        "No candidate WAV files found "
        "using filename diagnosis."
    )

else:

    candidate_summary = (
        candidates.groupby(
            "diagnosis"
        )
        .agg(
            wav_files=(
                "filename",
                "count"
            ),
            subjects=(
                "subject",
                "nunique"
            )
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
# SAVE
# ============================================================

inventory_file = (
    OUTPUT
    / "complete_restrictive_audio_inventory.csv"
)

df.to_csv(
    inventory_file,
    index=False
)

print("\n")
print("=" * 80)
print("SCAN COMPLETED")
print("=" * 80)

print("\nInventory saved to:")
print(inventory_file)

print("\nDO NOT CREATE TRAIN/VALIDATION/TEST SPLITS YET.")
print(
    "First inspect the folder and diagnosis counts."
)