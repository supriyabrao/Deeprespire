"""
============================================================
ARCE

Save Final Respiratory Cycles

Author : Supriya Rao
============================================================
"""

import soundfile as sf
import pandas as pd
from pathlib import Path


def save_cycles(
    audio,
    sr,
    cycles,
    output_dir,
    recording_name,
    label="Unknown"
):
    """
    Save extracted respiratory cycles.

    Parameters
    ----------
    audio : ndarray

    sr : int

    cycles : pandas.DataFrame

    output_dir : Path

    recording_name : str

    label : str

    Returns
    -------
    pandas.DataFrame
    """

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest = []

    for i, row in cycles.iterrows():

        start = int(row["start_time"] * sr)
        end = int(row["end_time"] * sr)

        signal = audio[start:end]

        filename = (
            f"{recording_name}"
            f"_C{i+1:03d}.wav"
        )

        filepath = output_dir / filename

        sf.write(
            filepath,
            signal,
            sr
        )

        manifest.append({

            "recording": recording_name,

            "cycle_id": i + 1,

            "filename": filename,

            "start_time": row["start_time"],

            "end_time": row["end_time"],

            "duration": row["duration"],

            "crcs": row["crcs"],

            "label": label

        })

    manifest = pd.DataFrame(manifest)

    manifest.to_csv(

        output_dir /
        f"{recording_name}_manifest.csv",

        index=False

    )

    return manifest