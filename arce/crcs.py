"""
============================================================
ARCE

Canonical Respiratory Cycle Scoring (CRCS)

Author : Supriya Rao
============================================================
"""

import json
import math
import pandas as pd

# ============================================================
# FEATURE GROUPS
# ============================================================

TEMPORAL = [
    "duration",
    "rms",
    "energy",
    "peak",
    "crest_factor"
]

STATISTICAL = [
    "mean",
    "std",
    "zcr",
    "skewness",
    "kurtosis"
]

SPECTRAL = [
    "centroid",
    "bandwidth",
    "rolloff",
    "flatness",
    "contrast",
    "entropy"
]

CEPSTRAL = []

for i in range(1, 14):
    CEPSTRAL.append(f"mfcc_mean_{i}")
    CEPSTRAL.append(f"mfcc_std_{i}")

# ============================================================
# LOAD PROFILE
# ============================================================

def load_profile(profile_path):

    with open(profile_path, "r") as f:
        profile = json.load(f)

    return profile

# ============================================================
# FEATURE SIMILARITY
# ============================================================

def feature_similarity(feature, value, profile):

    if feature not in profile:
        return None

    if pd.isna(value):
        return None

    mean = profile[feature]["mean"]
    std = profile[feature]["std"]

    if std < 1e-8:
        return 100.0

    similarity = math.exp(
        -((value - mean) ** 2) /
        (2 * std * std)
    )

    return similarity * 100

# ============================================================
# GROUP SCORE
# ============================================================

def compute_group_score(row, feature_group, profile):

    scores = []

    for feature in feature_group:

        if feature not in row.index:
            continue

        score = feature_similarity(
            feature,
            row[feature],
            profile
        )

        if score is not None:
            scores.append(score)

    if len(scores) == 0:
        return 0.0

    return sum(scores) / len(scores)

# ============================================================
# COMPUTE CRCS
# ============================================================

def compute_crcs(row, profile):

    temporal = compute_group_score(
        row,
        TEMPORAL,
        profile
    )

    statistical = compute_group_score(
        row,
        STATISTICAL,
        profile
    )

    spectral = compute_group_score(
        row,
        SPECTRAL,
        profile
    )

    cepstral = compute_group_score(
        row,
        CEPSTRAL,
        profile
    )

    crcs = (
        0.25 * temporal +
        0.20 * statistical +
        0.25 * spectral +
        0.30 * cepstral
    )

    return {
        "temporal_score": round(temporal, 3),
        "statistical_score": round(statistical, 3),
        "spectral_score": round(spectral, 3),
        "cepstral_score": round(cepstral, 3),
        "crcs": round(crcs, 3)
    }

# ============================================================
# SCORE CANDIDATES
# ============================================================

def score_candidates(df, profile):

    if df.empty:
        return df

    results = []

    for _, row in df.iterrows():

        scores = compute_crcs(
            row,
            profile
        )

        new_row = row.to_dict()
        new_row.update(scores)

        results.append(new_row)

    result_df = pd.DataFrame(results)

    result_df = result_df.sort_values(
        by="crcs",
        ascending=False
    ).reset_index(drop=True)

    print("\nStage 7")
    print("CRCS Computed")
    print("Candidates Scored :", len(result_df))

    print("\nTop 5 Candidates\n")

    print(
        result_df[
            [
                "candidate_id",
                "start_time",
                "end_time",
                "crcs"
            ]
        ].head()
    )

    return result_df