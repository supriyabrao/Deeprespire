"""
============================================================
ARCE

Universal Feature Extractor

Author : Supriya Rao
============================================================
"""

import librosa
import numpy as np
from scipy.stats import skew, kurtosis


def spectral_entropy(signal):

    spectrum = np.abs(np.fft.rfft(signal))
    spectrum += 1e-12
    spectrum /= np.sum(spectrum)

    return -np.sum(spectrum * np.log2(spectrum))


def extract_features(signal, sr):

    feat = {}

    feat["duration"] = len(signal) / sr

    feat["mean"] = np.mean(signal)

    feat["std"] = np.std(signal)

    feat["rms"] = np.sqrt(np.mean(signal ** 2))

    feat["energy"] = np.sum(signal ** 2)

    feat["peak"] = np.max(np.abs(signal))

    feat["crest_factor"] = feat["peak"] / (feat["rms"] + 1e-12)

    feat["zcr"] = np.mean(
        librosa.feature.zero_crossing_rate(signal)
    )

    feat["skewness"] = skew(signal)

    feat["kurtosis"] = kurtosis(signal)

    feat["centroid"] = np.mean(
        librosa.feature.spectral_centroid(
            y=signal,
            sr=sr
        )
    )

    feat["bandwidth"] = np.mean(
        librosa.feature.spectral_bandwidth(
            y=signal,
            sr=sr
        )
    )

    feat["rolloff"] = np.mean(
        librosa.feature.spectral_rolloff(
            y=signal,
            sr=sr
        )
    )

    feat["flatness"] = np.mean(
        librosa.feature.spectral_flatness(
            y=signal
        )
    )

    feat["contrast"] = np.mean(
        librosa.feature.spectral_contrast(
            y=signal,
            sr=sr
        )
    )

    feat["entropy"] = spectral_entropy(signal)

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=13
    )

    for i in range(13):

        feat[f"mfcc_mean_{i+1}"] = np.mean(mfcc[i])

        feat[f"mfcc_std_{i+1}"] = np.std(mfcc[i])

    return feat