"""
============================================================
ARCE V6

Complete Adaptive Respiratory Cycle Extraction Pipeline

Author : Supriya Rao
============================================================
"""

import librosa
import pandas as pd

from .candidate_proposal import CandidateProposal
from .clbm_verifier import verify_candidates

from .activity_detector import detect_activity
from .region_merger import merge_regions
from .adaptive_candidate_generator_v2 import generate_candidates

from .feature_extractor import extract_features

from .crcs import score_candidates

from .smart_nms import smart_nms
from .activity_detector_v2 import detect_activity


class ARCE:

    def __init__(
        self,
        clbm,
        feature_columns,
        canonical_profile
    ):

        self.generator = CandidateProposal()

        self.clbm = clbm

        self.feature_columns = feature_columns

        self.profile = canonical_profile

    def run(
        self,
        audio_file,
        sr=16000
    ):

        print("=" * 60)
        print("ARCE V6 PIPELINE")
        print("=" * 60)

        # ====================================================
        # Load Recording
        # ====================================================

        audio, sr = librosa.load(
            audio_file,
            sr=sr,
            mono=True
        )

        print("\nRecording Loaded")

        # ====================================================
        # Stage 1
        # Candidate Proposal
        # ====================================================

        proposals = self.generator.generate(
            audio,
            sr
        )

        print("\nStage 1")
        print("Candidate Proposals :", len(proposals))

        # ====================================================
        # Stage 2
        # CLBM Verification
        # ====================================================

        verified = verify_candidates(
            audio,
            sr,
            proposals,
            self.clbm,
            self.feature_columns
        )

        print("\nStage 2")
        print("Verified Candidates :", len(verified))

        # ====================================================
        # Stage 3
        # Activity Detection
        # ====================================================

        activity = detect_activity(
            audio,
            sr
        )
        print("\nStage 3")
        print("Activity Regions :", len(activity))
        print("\nDetected Activity Regions")
        print(activity)

        activity.to_csv(
            "activity_regions.csv",
            index=False
        )

        # ====================================================
        # Stage 4
        # Region Merger
        # ====================================================

        merged = merge_regions(activity)
        print("\nStage 4")
        print("Merged Regions :", len(merged))

        print("\nMerged Regions")
        print(merged)

        if hasattr(merged, "to_csv"):
            merged.to_csv(
                "merged_regions.csv",
                index=False
            )
        else:
            pd.DataFrame(
                merged,
                columns=["start_time", "end_time"]
            ).to_csv(
                "merged_regions.csv",
                index=False
            )

        # ====================================================
        # Stage 5
        # Adaptive Candidate Generation
        # ====================================================

        adaptive = generate_candidates(merged)
        print("\nStage 5")
        print("Adaptive Candidates :", len(adaptive))

        print("\nAdaptive Candidates")
        print(adaptive)

        adaptive.to_csv(
            "adaptive_candidates.csv",
            index=False
        )
    
        # ====================================================
        # Stage 6
        # Feature Extraction
        # ====================================================

        feature_rows = []

        for _, row in adaptive.iterrows():

            start = int(row.start_time * sr)
            end = int(row.end_time * sr)

            signal = audio[start:end]

            features = extract_features(
                signal,
                sr
            )

            new_row = row.to_dict()

            new_row.update(features)

            feature_rows.append(new_row)

        feature_df = pd.DataFrame(feature_rows)

        print("\nStage 6")
        print("Features Extracted :", len(feature_df))

        # ====================================================
        # Stage 7
        # CRCS
        # ====================================================

        scored = score_candidates(
            feature_df,
            self.profile
        )

        print("\nStage 7")
        print("CRCS Computed")

        # ====================================================
        # Stage 8
        # Smart NMS
        # ====================================================

        final_cycles = smart_nms(scored)

        print("\nStage 8")
        print("Final Respiratory Cycles :", len(final_cycles))

        print("=" * 60)

        return final_cycles