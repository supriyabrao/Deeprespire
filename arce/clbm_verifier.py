"""
============================================================
ARCE

Canonical Lung Beat Verification (CLBV)

Author : Supriya Rao
============================================================
"""

import pandas as pd
from .feature_extractor import extract_features


def verify_candidates(
    audio,
    sr,
    candidate_df,
    clbm,
    feature_columns
):
    """
    Verify candidate windows using CLBM.
    """

    print("=" * 60)
    print("CLBM Candidate Verification")
    print("=" * 60)

    features = []

    for _, row in candidate_df.iterrows():

        start = int(row["start_time"] * sr)
        end = int(row["end_time"] * sr)

        signal = audio[start:end]

        feat = extract_features(signal, sr)

        feat["candidate_id"] = row["candidate_id"]
        feat["start_time"] = row["start_time"]
        feat["end_time"] = row["end_time"]
        feat["duration"] = row["duration"]

        features.append(feat)

    feature_df = pd.DataFrame(features)

    X = feature_df[feature_columns]

    prediction = clbm.model.predict(X)
    score = clbm.model.decision_function(X)

    feature_df["prediction"] = prediction
    feature_df["score"] = score

    accepted_df = feature_df[
        feature_df["prediction"] == 1
    ].reset_index(drop=True)

    print()
    print("Total Candidates :", len(feature_df))
    print("Accepted         :", len(accepted_df))
    print("Rejected         :", len(feature_df) - len(accepted_df))
    print()

    return accepted_df