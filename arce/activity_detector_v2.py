"""
============================================================
ARCE V2

Improved Respiratory Activity Detector

Author : Supriya Rao
============================================================
"""

import numpy as np
import pandas as pd
import librosa

from scipy.ndimage import (
    gaussian_filter1d,
    binary_closing,
    binary_opening
)


def detect_activity(
    audio,
    sr,
    frame_length=1024,
    hop_length=256,
    sigma=3,
    alpha=0.5,
    min_duration=0.40,
    gap=0.30
):
    """
    Improved Respiratory Activity Detection
    """

    # --------------------------------------------------
    # RMS Envelope
    # --------------------------------------------------

    rms = librosa.feature.rms(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length
    )[0]

    times = librosa.frames_to_time(
        np.arange(len(rms)),
        sr=sr,
        hop_length=hop_length
    )

    # --------------------------------------------------
    # Smooth Envelope
    # --------------------------------------------------

    smooth = gaussian_filter1d(
        rms,
        sigma=sigma
    )

    # --------------------------------------------------
    # Adaptive Threshold
    # --------------------------------------------------

    threshold = (
        smooth.mean() +
        alpha * smooth.std()
    )

    mask = smooth > threshold

    # --------------------------------------------------
    # Morphological Filtering
    # --------------------------------------------------

    mask = binary_closing(
        mask,
        structure=np.ones(5)
    )

    mask = binary_opening(
        mask,
        structure=np.ones(3)
    )

    # --------------------------------------------------
    # Extract Regions
    # --------------------------------------------------

    regions = []

    inside = False

    start = None

    for i, flag in enumerate(mask):

        if flag and not inside:

            start = times[i]
            inside = True

        elif not flag and inside:

            end = times[i]

            if end - start >= min_duration:

                regions.append([
                    start,
                    end,
                    end - start
                ])

            inside = False

    if inside:

        end = times[-1]

        if end - start >= min_duration:

            regions.append([
                start,
                end,
                end - start
            ])

    # --------------------------------------------------
    # Merge Nearby Regions
    # --------------------------------------------------

    merged = []

    for region in regions:

        if not merged:

            merged.append(region)
            continue

        gap_size = region[0] - merged[-1][1]

        if gap_size <= gap:

            merged[-1][1] = region[1]
            merged[-1][2] = merged[-1][1] - merged[-1][0]

        else:

            merged.append(region)

    return pd.DataFrame(
        merged,
        columns=[
            "start_time",
            "end_time",
            "duration"
        ]
    )