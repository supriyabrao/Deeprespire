"""
============================================================
ARCE V2

Signal Processing Module

Author : Supriya Rao
============================================================
"""

import numpy as np

from scipy.signal import butter
from scipy.signal import filtfilt
from scipy.signal import hilbert
from scipy.signal import savgol_filter

from config import *

# ============================================================
# Remove DC Offset
# ============================================================

def remove_dc(audio):

    return audio - np.mean(audio)


# ============================================================
# Normalize Audio
# ============================================================

def normalize_audio(audio):

    maximum = np.max(np.abs(audio))

    if maximum == 0:

        return audio

    return audio / maximum


# ============================================================
# Butterworth Band-pass Filter
# ============================================================

def bandpass_filter(audio, sample_rate):

    nyquist = sample_rate / 2

    low = LOWCUT_FREQ / nyquist

    high = HIGHCUT_FREQ / nyquist

    b, a = butter(

        FILTER_ORDER,

        [low, high],

        btype="band"

    )

    filtered = filtfilt(

        b,

        a,

        audio

    )

    return filtered


# ============================================================
# Complete Audio Preprocessing
# ============================================================

def preprocess_audio(audio, sample_rate):

    audio = remove_dc(audio)

    audio = bandpass_filter(

        audio,

        sample_rate

    )

    audio = normalize_audio(audio)

    return audio


# ============================================================
# Hilbert Envelope
# ============================================================

def compute_envelope(audio):

    analytic = hilbert(audio)

    envelope = np.abs(analytic)

    return envelope


# ============================================================
# Envelope Smoothing
# ============================================================

def smooth_envelope(envelope):

    smoothed = savgol_filter(

        envelope,

        window_length=SMOOTHING_WINDOW,

        polyorder=SMOOTHING_POLYORDER

    )

    return smoothed


# ============================================================
# Respiratory Activity Detection
# ============================================================

def compute_activity_mask(envelope):

    threshold = (

        np.mean(envelope)

        +

        ACTIVITY_THRESHOLD_FACTOR *

        np.std(envelope)

    )

    activity = envelope >= threshold

    return activity.astype(np.uint8)


# ============================================================
# Connected Respiratory Regions
# ============================================================

def extract_regions(mask):

    regions = []

    start = None

    for index, value in enumerate(mask):

        if value == 1 and start is None:

            start = index

        elif value == 0 and start is not None:

            end = index

            regions.append((start, end))

            start = None

    if start is not None:

        regions.append(

            (

                start,

                len(mask)-1

            )

        )

    return regions


# ============================================================
# Merge Nearby Regions
# ============================================================

def merge_regions(

    regions,

    sample_rate

):

    if len(regions) == 0:

        return []

    merged = []

    gap = int(

        MERGE_GAP_DURATION *

        sample_rate

    )

    current_start, current_end = regions[0]

    for start, end in regions[1:]:

        if start-current_end <= gap:

            current_end = end

        else:

            merged.append(

                (

                    current_start,

                    current_end

                )

            )

            current_start = start

            current_end = end

    merged.append(

        (

            current_start,

            current_end

        )

    )

    return merged


# ============================================================
# Respiratory Cycle Validation
# ============================================================

def validate_cycle(

    audio,

    start,

    end,

    sample_rate

):

    duration = (

        end-start

    ) / sample_rate

    if duration < MIN_CYCLE_DURATION:

        return False

    if duration > MAX_CYCLE_DURATION:

        return False

    cycle = audio[start:end]

    energy = np.mean(

        cycle**2

    )

    if energy < MIN_CYCLE_ENERGY:

        return False

    return True


# ============================================================
# Respiratory Cycle Energy
# ============================================================

def cycle_energy(cycle):

    return np.mean(cycle**2)


# ============================================================
# Respiratory Cycle RMS
# ============================================================

def cycle_rms(cycle):

    return np.sqrt(

        np.mean(

            cycle**2

        )

    )


# ============================================================
# Respiratory Cycle Duration
# ============================================================

def cycle_duration(

    start,

    end,

    sample_rate

):

    return (

        end-start

    ) / sample_rate


# ============================================================
# Test Module
# ============================================================

if __name__ == "__main__":

    print("="*60)

    print("ARCE Signal Processing Module Loaded")

    print("="*60)