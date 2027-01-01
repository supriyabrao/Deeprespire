import pandas as pd
from sklearn.model_selection import train_test_split

# ============================================================
# PATH
# ============================================================

MANIFEST = r"D:\infectious\infectious_final_manifest.csv"

TRAIN_OUT = r"D:\infectious\train_manifest.csv"
VAL_OUT   = r"D:\infectious\val_manifest.csv"
TEST_OUT  = r"D:\infectious\test_manifest.csv"


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(MANIFEST)

print("\n========================================")
print("CREATING DATASET SPLIT")
print("========================================")

print("\nTotal recordings:", len(df))


# ============================================================
# CREATE SUBJECT-LEVEL TABLE
# ============================================================

subjects = (
    df[["subject_id", "disease", "label"]]
    .drop_duplicates()
)

print("\nTotal subjects:", len(subjects))

print("\nSubjects by class:")
print(subjects["disease"].value_counts())


# ============================================================
# TRAIN / TEMP
# ============================================================

train_subjects, temp_subjects = train_test_split(
    subjects,
    test_size=0.30,
    stratify=subjects["label"],
    random_state=42
)


# ============================================================
# VALIDATION / TEST
# ============================================================

val_subjects, test_subjects = train_test_split(
    temp_subjects,
    test_size=0.50,
    stratify=temp_subjects["label"],
    random_state=42
)


# ============================================================
# MAP SUBJECTS BACK TO RECORDINGS
# ============================================================

train_df = df[
    df["subject_id"].isin(train_subjects["subject_id"])
].copy()

val_df = df[
    df["subject_id"].isin(val_subjects["subject_id"])
].copy()

test_df = df[
    df["subject_id"].isin(test_subjects["subject_id"])
].copy()


# ============================================================
# SAVE
# ============================================================

train_df.to_csv(TRAIN_OUT, index=False)
val_df.to_csv(VAL_OUT, index=False)
test_df.to_csv(TEST_OUT, index=False)


# ============================================================
# REPORT
# ============================================================

def report(name, data):

    print(f"\n========== {name} ==========")

    print("Subjects:", data["subject_id"].nunique())
    print("Recordings:", len(data))

    print("\nClass distribution:")
    print(data["disease"].value_counts())

    print("\nPercentage:")
    print(
        (data["disease"].value_counts(normalize=True) * 100)
        .round(2)
    )


report("TRAIN", train_df)
report("VALIDATION", val_df)
report("TEST", test_df)


# ============================================================
# CHECK SUBJECT LEAKAGE
# ============================================================

train_ids = set(train_df["subject_id"])
val_ids = set(val_df["subject_id"])
test_ids = set(test_df["subject_id"])

print("\n========================================")
print("SUBJECT LEAKAGE CHECK")
print("========================================")

print("Train ∩ Validation:", len(train_ids & val_ids))
print("Train ∩ Test:", len(train_ids & test_ids))
print("Validation ∩ Test:", len(val_ids & test_ids))

print("\n========================================")
print("SPLIT COMPLETE")
print("========================================")

print("\nSaved:")
print(TRAIN_OUT)
print(VAL_OUT)
print(TEST_OUT)