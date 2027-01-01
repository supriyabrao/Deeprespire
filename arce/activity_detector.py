"""
============================================================
ARCE

Respiratory Activity Detector

Author : Supriya Rao
============================================================
"""

import librosa
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


FRAME_LENGTH = 1024
HOP_LENGTH = 256


def detect_activity(audio, sr):

    rms = librosa.feature.rms(
        y=audio,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    times = librosa.frames_to_time(
        np.arange(len(rms)),
        sr=sr,
        hop_length=HOP_LENGTH
    )

    smooth = gaussian_filter1d(
        rms,
        sigma=3
    )

    threshold = smooth.mean() + 0.5 * smooth.std()

    mask = smooth > threshold

    regions = []

    inside = False

    start = 0

    for i, flag in enumerate(mask):

        if flag and not inside:

            start = i
            inside = True

        elif not flag and inside:

            end = i

            regions.append([
                times[start],
                times[end],
                times[end] - times[start]
            ])

            inside = False

    if inside:

        regions.append([
            times[start],
            times[-1],
            times[-1] - times[start]
        ])

    return pd.DataFrame(
        regions,
        columns=[
            "start_time",
            "end_time",
            "duration"
        ]
    )