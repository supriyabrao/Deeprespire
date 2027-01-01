"""
============================================================
ARCE

Smart Non-Maximum Suppression (SNMS)

Author : Supriya Rao
Version : 1.0
============================================================
"""

import pandas as pd


def overlap_ratio(a_start, a_end, b_start, b_end):
    """
    Compute overlap ratio between two intervals.
    """

    intersection = max(
        0,
        min(a_end, b_end) - max(a_start, b_start)
    )

    len_a = a_end - a_start
    len_b = b_end - b_start

    shorter = min(len_a, len_b)

    if shorter <= 0:
        return 0

    return intersection / shorter


def smart_nms(
    candidates,
    overlap_threshold=0.50
):
    """
    Apply Smart Non-Maximum Suppression.

    Parameters
    ----------
    candidates : pandas.DataFrame

    overlap_threshold : float

    Returns
    -------
    pandas.DataFrame
    """

    if len(candidates) == 0:
        return candidates

    candidates = candidates.sort_values(
        by="crcs",
        ascending=False
    ).reset_index(drop=True)

    selected = []

    for _, row in candidates.iterrows():

        keep = True

        for chosen in selected:

            overlap = overlap_ratio(
                row["start_time"],
                row["end_time"],
                chosen["start_time"],
                chosen["end_time"]
            )

            if overlap >= overlap_threshold:
                keep = False
                break

        if keep:
            selected.append(row)

    return pd.DataFrame(selected)