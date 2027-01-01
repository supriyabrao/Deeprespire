"""
============================================================
ARCE

Adaptive Candidate Generator (ACG)

Author : Supriya Rao
Version : 1.0
============================================================
"""

import pandas as pd


def generate_candidates(
    merged_regions,
    window_sizes=(1.5, 2.0, 2.5, 3.0),
    overlap=0.25
):
    """
    Generate adaptive respiratory cycle candidates.

    Parameters
    ----------
    merged_regions : pandas.DataFrame

    window_sizes : tuple

    overlap : float

    Returns
    -------
    pandas.DataFrame
    """

    candidates = []

    candidate_id = 1

    region_id = 1

    for _, region in merged_regions.iterrows():

        region_start = region["start_time"]
        region_end = region["end_time"]

        region_length = region_end - region_start

        for window in window_sizes:

            if region_length < window:
                continue

            step = window * (1 - overlap)

            start = region_start

            while start + window <= region_end:

                candidates.append([
                    f"C{candidate_id:05d}",
                    region_id,
                    round(start, 3),
                    round(start + window, 3),
                    round(window, 3)
                ])

                candidate_id += 1

                start += step

        region_id += 1

    return pd.DataFrame(
        candidates,
        columns=[
            "candidate_id",
            "region_id",
            "start_time",
            "end_time",
            "duration"
        ]
    )