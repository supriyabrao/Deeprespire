"""
============================================================
DLBEA

Log-Mel Spectrogram Generator

Author : Supriya Rao
============================================================
"""

import librosa
import numpy as np
import pandas as pd

from pathlib import Path


class LogMelGenerator:

    def __init__(
        self,
        sr=16000,
        n_mels=128,
        n_fft=1024,
        hop_length=256,
        target_frames=128
    ):

        self.sr = sr
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.target_frames = target_frames

    # --------------------------------------------------------

    def generate(self, wav_file):

        audio, sr = librosa.load(
            wav_file,
            sr=self.sr,
            mono=True
        )

        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            power=2.0
        )

        logmel = librosa.power_to_db(
            mel,
            ref=np.max
        )

        # ----------------------------------------------
        # Resize to fixed width
        # ----------------------------------------------

        if logmel.shape[1] < self.target_frames:

            pad = self.target_frames - logmel.shape[1]

            logmel = np.pad(
                logmel,
                ((0, 0), (0, pad)),
                mode="constant"
            )

        else:

            logmel = logmel[:, :self.target_frames]

        return logmel

    # --------------------------------------------------------

    def save(
        self,
        wav_file,
        output_file
    ):

        feature = self.generate(
            wav_file
        )

        np.save(
            output_file,
            feature
        )

        return feature