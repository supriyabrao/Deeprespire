"""
============================================================
ARCE V2

Adaptive Candidate Generator

Author : Supriya Rao
============================================================
"""

import pandas as pd


def generate_candidates(
    regions,
    min_window=1.5,
    max_window=3.5,
    step=0.5,
    overlap=0.50,
    margin=0.25
):
    """
    Generate dense candidate windows around
    respiratory activity regions.
    """

    candidates = []

    candidate_id = 1

    windows = []

    w = min_window

    while w <= max_window + 1e-6:
        windows.append(round(w, 2))
        w += step

    for region_id, row in regions.iterrows():

        region_start = max(0.0, row["start_time"] - margin)
        region_end = row["end_time"] + margin

        region_length = region_end - region_start

        for window in windows:

            stride = window * (1 - overlap)

            if region_length <= window:

                candidates.append({
                    "candidate_id": f"C{candidate_id:05d}",
                    "region_id": region_id + 1,
                    "start_time": round(region_start, 3),
                    "end_time": round(region_start + window, 3),
                    "duration": round(window, 3)
                })

                candidate_id += 1
                continue

            start = region_start

            while start + window <= region_end + 1e-6:

                candidates.append({
                    "candidate_id": f"C{candidate_id:05d}",
                    "region_id": region_id + 1,
                    "start_time": round(start, 3),
                    "end_time": round(start + window, 3),
                    "duration": round(window, 3)
                })

                candidate_id += 1

                start += stride

    return pd.DataFrame(candidates)