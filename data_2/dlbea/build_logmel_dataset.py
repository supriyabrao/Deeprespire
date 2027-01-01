"""
============================================================
DLBEA

Build Log-Mel Dataset

Author : Supriya Rao
============================================================
"""

import pandas as pd
from pathlib import Path

from dlbea.logmel_generator import LogMelGenerator


class DatasetBuilder:

    def __init__(self):

        self.generator = LogMelGenerator()

    def build(
        self,
        input_dir,
        output_dir,
        label
    ):

        input_dir = Path(input_dir)
        output_dir = Path(output_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        manifest = []

        wav_files = sorted(
            input_dir.glob("*.wav")
        )

        print("=" * 60)
        print("Building Log-Mel Dataset")
        print("=" * 60)

        print("\nInput Folder :", input_dir)
        print("Total WAV Files :", len(wav_files))
        print()

        for wav in wav_files:

            feature = self.generator.generate(wav)

            npy_file = output_dir / (
                wav.stem + ".npy"
            )

            self.generator.save(
                wav,
                npy_file
            )

            manifest.append({

                "file": npy_file.name,

                "label": label,

                "shape": feature.shape

            })

            print("Processed :", wav.name)

        manifest = pd.DataFrame(manifest)

        manifest.to_csv(

            output_dir / "manifest.csv",

            index=False

        )

        print()
        print("=" * 60)
        print("Dataset Created Successfully")
        print("=" * 60)

        print("Features :", len(manifest))

        return manifest