"""
============================================================
ARCE

Respiratory Region Merger (RRM)

Author : Supriya Rao
Version : 1.0
============================================================
"""

import pandas as pd


def merge_regions(
    regions,
    gap_threshold=0.30
):
    """
    Merge neighbouring respiratory activity regions.

    Parameters
    ----------
    regions : pandas.DataFrame

    gap_threshold : float
        Maximum allowed silence between two regions (seconds)

    Returns
    -------
    pandas.DataFrame
    """

    if len(regions) == 0:
        return regions

    regions = regions.sort_values(
        by="start_time"
    ).reset_index(drop=True)

    merged = []

    current_start = regions.loc[0, "start_time"]
    current_end = regions.loc[0, "end_time"]

    for i in range(1, len(regions)):

        next_start = regions.loc[i, "start_time"]
        next_end = regions.loc[i, "end_time"]

        gap = next_start - current_end

        if gap <= gap_threshold:

            current_end = max(
                current_end,
                next_end
            )

        else:

            merged.append([
                current_start,
                current_end,
                current_end - current_start
            ])

            current_start = next_start
            current_end = next_end

    merged.append([
        current_start,
        current_end,
        current_end - current_start
    ])

    return pd.DataFrame(
        merged,
        columns=[
            "start_time",
            "end_time",
            "duration"
        ]
    )