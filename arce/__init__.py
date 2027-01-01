"""
============================================================
ARCE Package

Adaptive Respiratory Cycle Extraction

Author : Supriya Rao
============================================================
"""

from .feature_extractor import extract_features

from .activity_detector import detect_activity
from .region_merger import merge_regions
from .adaptive_candidate_generator import generate_candidates

from .candidate_proposal import CandidateProposal
from .filter_clbm import CLBM
from .clbm_verifier import verify_candidates

from .crcs import (
    load_profile,
    compute_crcs,
    score_candidates,
)

from .smart_nms import smart_nms

from .pipeline import ARCE


__all__ = [

    "extract_features",

    "detect_activity",
    "merge_regions",
    "generate_candidates",

    "CandidateProposal",
    "CLBM",
    "verify_candidates",

    "load_profile",
    "compute_crcs",
    "score_candidates",

    "smart_nms",

    "ARCE",
]

__version__ = "6.0"