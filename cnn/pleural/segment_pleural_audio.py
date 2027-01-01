import os
import io
import zipfile
import numpy as np
import pandas as pd
import soundfile as sf
import librosa


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"

PLEURAL_DATASET = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "pleural"
)

# HLS-CMDS extracted folder
HLS_ROOT = (
    r"C:\Users\supri\Desktop\pleural\2"
    r"\HLS-CMDS Heart and Lung Sounds Dataset "
    r"Recorded from a Clinical Manikin using Digital Stethoscope"
)

# Parent folder containing the clinical dataset
PLEURAL_SOURCE_ROOT = r"C:\Users\supri\Desktop\pleural"

SEGMENT_ROOT = os.path.join(
    PLEURAL_DATASET,
    "segments"
)

os.makedirs(
    SEGMENT_ROOT,
    exist_ok=True
)


# ============================================================
# AUDIO CONFIGURATION
# ============================================================

TARGET_SR = 16000

WINDOW_SEC = 2.0
STRIDE_SEC = 1.0

WINDOW_SAMPLES = int(
    TARGET_SR * WINDOW_SEC
)

STRIDE_SAMPLES = int(
    TARGET_SR * STRIDE_SEC
)


# ============================================================
# SPLIT FILES
# ============================================================

SPLITS = {

    "train":
        os.path.join(
            PLEURAL_DATASET,
            "train.csv"
        ),

    "validation":
        os.path.join(
            PLEURAL_DATASET,
            "validation.csv"
        ),

    "test":
        os.path.join(
            PLEURAL_DATASET,
            "test.csv"
        )
}


# ============================================================
# MANIFEST COLUMNS
# ============================================================

MANIFEST_COLUMNS = [

    "segment_path",
    "source",
    "dataset_version",
    "original_label",
    "target",
    "patient_or_case_id",
    "recording_id",
    "split",
    "segment_index",
    "start_sec",
    "end_sec",
    "sample_rate",
    "duration_sec"

]


# ============================================================
# GLOBAL ZIP OBJECTS
# ============================================================

LS_ZIP = None
MIX_ZIP = None


# ============================================================
# FIND NESTED HLS ZIP FILES
# ============================================================

def find_hls_zip_files():

    print()
    print("=" * 70)
    print("CHECKING HLS-CMDS DATASET")
    print("=" * 70)

    print()
    print(
        "HLS-CMDS root:"
    )

    print(
        HLS_ROOT
    )

    print()
    print(
        "Exists :",
        os.path.isdir(HLS_ROOT)
    )

    if not os.path.isdir(HLS_ROOT):

        raise FileNotFoundError(
            "HLS-CMDS folder not found:\n"
            + HLS_ROOT
        )


    ls_files = []
    mix_files = []


    # --------------------------------------------------------
    # Search recursively
    # --------------------------------------------------------

    for root, dirs, files in os.walk(
        HLS_ROOT
    ):

        for filename in files:

            lower = filename.lower()

            full_path = os.path.join(
                root,
                filename
            )


            if lower == "ls.zip":

                ls_files.append(
                    full_path
                )


            elif lower == "mix.zip":

                mix_files.append(
                    full_path
                )


    print()
    print(
        "LS.zip files found :",
        len(ls_files)
    )

    for path in ls_files:

        print(
            " ",
            path
        )


    print()
    print(
        "Mix.zip files found :",
        len(mix_files)
    )

    for path in mix_files:

        print(
            " ",
            path
        )


    if len(ls_files) == 0:

        raise FileNotFoundError(
            "LS.zip was not found inside:\n"
            + HLS_ROOT
        )


    if len(mix_files) == 0:

        raise FileNotFoundError(
            "Mix.zip was not found inside:\n"
            + HLS_ROOT
        )


    # --------------------------------------------------------
    # If duplicate copies exist, use largest
    # --------------------------------------------------------

    ls_selected = max(
        ls_files,
        key=os.path.getsize
    )

    mix_selected = max(
        mix_files,
        key=os.path.getsize
    )


    print()
    print(
        "Selected LS.zip:"
    )

    print(
        ls_selected
    )


    print()
    print(
        "Selected Mix.zip:"
    )

    print(
        mix_selected
    )


    return (
        ls_selected,
        mix_selected
    )


# ============================================================
# OPEN HLS ZIP FILES
# ============================================================

def open_hls_archives():

    global LS_ZIP
    global MIX_ZIP


    ls_path, mix_path = (
        find_hls_zip_files()
    )


    LS_ZIP = zipfile.ZipFile(
        ls_path,
        "r"
    )


    MIX_ZIP = zipfile.ZipFile(
        mix_path,
        "r"
    )


    print()
    print(
        "LS.zip audio entries :",
        len(
            LS_ZIP.namelist()
        )
    )


    print(
        "Mix.zip audio entries :",
        len(
            MIX_ZIP.namelist()
        )
    )


    print()
    print(
        "HLS-CMDS ZIP archives opened successfully."
    )


# ============================================================
# FIND FILE INSIDE ZIP
# ============================================================

def find_zip_member(
    archive,
    filename
):

    filename = str(
        filename
    ).strip()


    filename = filename.replace(
        "\\",
        "/"
    )


    basename = os.path.basename(
        filename
    )


    names = archive.namelist()


    # --------------------------------------------------------
    # Exact path
    # --------------------------------------------------------

    target = (
        filename
        .lower()
        .lstrip("./")
    )


    for name in names:

        normalized = (
            name
            .replace(
                "\\",
                "/"
            )
            .lower()
            .lstrip("./")
        )


        if normalized == target:

            return name


    # --------------------------------------------------------
    # Basename match
    # --------------------------------------------------------

    matches = []


    for name in names:

        if (
            os.path.basename(
                name
            ).lower()
            ==
            basename.lower()
        ):

            matches.append(
                name
            )


    if len(matches) == 1:

        return matches[0]


    if len(matches) > 1:

        # Prefer LS/ or Mix/ directory
        for name in matches:

            normalized = (
                name
                .replace(
                    "\\",
                    "/"
                )
                .lower()
            )


            if (
                "/ls/"
                in
                normalized
            ):

                return name


            if (
                "/mix/"
                in
                normalized
            ):

                return name


        # Otherwise shortest path
        matches.sort(
            key=len
        )

        return matches[0]


    return None


# ============================================================
# LOAD AUDIO FROM HLS ZIP
# ============================================================

def load_audio_from_hls(
    archive_type,
    filename
):

    if archive_type == "LS":

        archive = LS_ZIP

    elif archive_type == "Mix":

        archive = MIX_ZIP

    else:

        raise ValueError(
            "Invalid HLS archive type."
        )


    member = find_zip_member(
        archive,
        filename
    )


    if member is None:

        raise FileNotFoundError(
            f"{filename} not found inside "
            f"{archive_type}.zip"
        )


    audio_bytes = archive.read(
        member
    )


    audio, sr = sf.read(
        io.BytesIO(
            audio_bytes
        ),
        always_2d=False
    )


    return audio, sr


# ============================================================
# LOAD NORMAL WAV FILE
# ============================================================

def load_audio_from_file(
    path
):

    audio, sr = sf.read(
        path,
        always_2d=False
    )

    return audio, sr


# ============================================================
# PREPROCESS AUDIO
# ============================================================

def preprocess_audio(
    audio,
    sr
):

    # --------------------------------------------------------
    # Stereo → mono
    # --------------------------------------------------------

    if audio.ndim > 1:

        audio = np.mean(
            audio,
            axis=1
        )


    # --------------------------------------------------------
    # Float32
    # --------------------------------------------------------

    audio = audio.astype(
        np.float32
    )


    # --------------------------------------------------------
    # Resampling
    # --------------------------------------------------------

    if sr != TARGET_SR:

        audio = librosa.resample(
            audio,
            orig_sr=sr,
            target_sr=TARGET_SR
        )

        sr = TARGET_SR


    # --------------------------------------------------------
    # Remove NaN / Inf
    # --------------------------------------------------------

    audio = np.nan_to_num(
        audio
    )


    # --------------------------------------------------------
    # Peak normalization
    # --------------------------------------------------------

    peak = np.max(
        np.abs(audio)
    )


    if peak > 0:

        audio = (
            audio / peak
        )


    return audio, sr


# ============================================================
# RECURSIVELY FIND CLINICAL AUDIO
# ============================================================

def find_clinical_audio(
    filename
):

    target = os.path.basename(
        str(filename)
    ).lower()


    # Search the entire pleural directory
    # but ignore the HLS-CMDS folder.

    for root, dirs, files in os.walk(
        PLEURAL_SOURCE_ROOT
    ):

        # Prevent searching HLS-CMDS
        dirs[:] = [

            d

            for d in dirs

            if "hls-cmds" not in d.lower()

        ]


        for file in files:

            if (
                file.lower()
                ==
                target
            ):

                return os.path.join(
                    root,
                    file
                )


    return None


# ============================================================
# LOAD AUDIO FOR ONE CSV ROW
# ============================================================

def load_audio_for_row(
    row
):

    source = str(
        row.get(
            "source",
            ""
        )
    ).strip()


    archive_path = str(
        row.get(
            "archive_path",
            ""
        )
    ).strip()


    file_name = str(
        row.get(
            "file_name",
            ""
        )
    ).strip()


    # ========================================================
    # HLS-CMDS
    # ========================================================

    if source == "HLS-CMDS":

        if "LS.zip" in archive_path:

            audio, sr = (
                load_audio_from_hls(
                    "LS",
                    file_name
                )
            )


            return preprocess_audio(
                audio,
                sr
            )


        if "Mix.zip" in archive_path:

            audio, sr = (
                load_audio_from_hls(
                    "Mix",
                    file_name
                )
            )


            return preprocess_audio(
                audio,
                sr
            )


        raise FileNotFoundError(
            "Unknown HLS archive path:\n"
            + archive_path
        )


    # ========================================================
    # CLINICAL DATASET
    # ========================================================

    clinical_path = (
        find_clinical_audio(
            file_name
        )
    )


    if clinical_path is None:

        raise FileNotFoundError(
            "Clinical audio not found:\n"
            + file_name
        )


    audio, sr = (
        load_audio_from_file(
            clinical_path
        )
    )


    return preprocess_audio(
        audio,
        sr
    )


# ============================================================
# CREATE 2-SECOND SEGMENTS
# ============================================================

def create_segments(
    audio
):

    total_samples = len(
        audio
    )


    segments = []


    # --------------------------------------------------------
    # Short recordings
    # --------------------------------------------------------

    if total_samples < WINDOW_SAMPLES:

        padded = np.zeros(
            WINDOW_SAMPLES,
            dtype=np.float32
        )


        padded[
            :total_samples
        ] = audio


        segments.append(
            (
                padded,
                0,
                total_samples
            )
        )


        return segments


    # --------------------------------------------------------
    # Sliding window
    # --------------------------------------------------------

    start = 0


    while (

        start
        +
        WINDOW_SAMPLES

        <=

        total_samples

    ):

        end = (
            start
            +
            WINDOW_SAMPLES
        )


        segment = audio[
            start:end
        ]


        segments.append(
            (
                segment.copy(),
                start,
                end
            )
        )


        start += STRIDE_SAMPLES


    return segments


# ============================================================
# SAFE NAME
# ============================================================

def safe_name(
    value
):

    value = str(
        value
    )


    for char in [

        "\\",
        "/",
        ":",
        "*",
        "?",
        "\"",
        "<",
        ">",
        "|",
        " "

    ]:

        value = value.replace(
            char,
            "_"
        )


    return value


# ============================================================
# PROCESS SPLIT
# ============================================================

def process_split(
    split_name,
    csv_path
):

    print()
    print("=" * 70)
    print(
        f"PROCESSING {split_name.upper()}"
    )
    print("=" * 70)


    df = pd.read_csv(
        csv_path
    )


    print()
    print(
        "Input recordings :",
        len(df)
    )


    print()
    print(
        "Class distribution:"
    )


    print(
        df[
            "target"
        ].value_counts()
    )


    output_dir = os.path.join(
        SEGMENT_ROOT,
        split_name
    )


    os.makedirs(
        output_dir,
        exist_ok=True
    )


    manifest = []


    verified = 0
    failed = 0
    total_segments = 0


    # ========================================================
    # PROCESS EACH RECORDING
    # ========================================================

    for index, row in df.iterrows():

        try:

            audio, sr = (
                load_audio_for_row(
                    row
                )
            )


            verified += 1


            segments = create_segments(
                audio
            )


            recording_id = str(
                row.get(
                    "recording_id",
                    index
                )
            )


            recording_folder = safe_name(
                recording_id
            )


            recording_dir = os.path.join(
                output_dir,
                recording_folder
            )


            os.makedirs(
                recording_dir,
                exist_ok=True
            )


            # ------------------------------------------------
            # Save segments
            # ------------------------------------------------

            for (

                segment_index,

                (
                    segment,
                    start_sample,
                    end_sample
                )

            ) in enumerate(
                segments
            ):


                filename = (

                    f"{recording_folder}"
                    f"_seg_"
                    f"{segment_index:04d}"
                    ".wav"

                )


                segment_path = os.path.join(
                    recording_dir,
                    filename
                )


                sf.write(
                    segment_path,
                    segment,
                    TARGET_SR
                )


                start_sec = (
                    start_sample
                    /
                    TARGET_SR
                )


                end_sec = (
                    end_sample
                    /
                    TARGET_SR
                )


                manifest.append({

                    "segment_path":
                        os.path.relpath(
                            segment_path,
                            SEGMENT_ROOT
                        ),

                    "source":
                        row.get(
                            "source",
                            ""
                        ),

                    "dataset_version":
                        row.get(
                            "dataset_version",
                            ""
                        ),

                    "original_label":
                        row.get(
                            "original_label",
                            ""
                        ),

                    "target":
                        row.get(
                            "target",
                            ""
                        ),

                    "patient_or_case_id":
                        row.get(
                            "patient_or_case_id",
                            ""
                        ),

                    "recording_id":
                        row.get(
                            "recording_id",
                            ""
                        ),

                    "split":
                        split_name,

                    "segment_index":
                        segment_index,

                    "start_sec":
                        round(
                            start_sec,
                            3
                        ),

                    "end_sec":
                        round(
                            end_sec,
                            3
                        ),

                    "sample_rate":
                        TARGET_SR,

                    "duration_sec":
                        round(
                            len(segment)
                            /
                            TARGET_SR,
                            3
                        )

                })


                total_segments += 1


        except Exception as e:

            failed += 1


            print()
            print(
                "AUDIO PROCESSING FAILED"
            )


            print(
                "File:",
                row.get(
                    "file_name",
                    "UNKNOWN"
                )
            )


            print(
                "Archive:",
                row.get(
                    "archive_path",
                    "UNKNOWN"
                )
            )


            print(
                "Error:",
                e
            )


    # ========================================================
    # SAVE MANIFEST
    # ========================================================

    manifest_df = pd.DataFrame(
        manifest,
        columns=MANIFEST_COLUMNS
    )


    manifest_path = os.path.join(
        PLEURAL_DATASET,
        f"{split_name}_segments.csv"
    )


    manifest_df.to_csv(
        manifest_path,
        index=False
    )


    print()
    print(
        "Recordings verified :",
        verified
    )


    print(
        "Recordings failed   :",
        failed
    )


    print(
        "Segments created    :",
        total_segments
    )


    print()
    print(
        "Manifest:"
    )


    print(
        manifest_path
    )


    return {

        "split":
            split_name,

        "recordings":
            len(df),

        "verified":
            verified,

        "failed":
            failed,

        "segments":
            total_segments

    }


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("PLEURAL AUDIO VERIFICATION + SEGMENTATION")
    print("=" * 70)


    print()
    print(
        "Project Root :",
        PROJECT_ROOT
    )


    print(
        "HLS Root :",
        HLS_ROOT
    )


    print(
        "Pleural Dataset :",
        PLEURAL_DATASET
    )


    print(
        "Segment Root :",
        SEGMENT_ROOT
    )


    print()
    print(
        "Target Sample Rate :",
        TARGET_SR
    )


    print(
        "Window Duration :",
        WINDOW_SEC,
        "seconds"
    )


    print(
        "Stride :",
        STRIDE_SEC,
        "seconds"
    )


    # ========================================================
    # OPEN HLS ARCHIVES
    # ========================================================

    open_hls_archives()


    # ========================================================
    # PROCESS SPLITS
    # ========================================================

    summaries = []


    for split_name, csv_path in SPLITS.items():

        result = process_split(
            split_name,
            csv_path
        )


        summaries.append(
            result
        )


    # ========================================================
    # SUMMARY
    # ========================================================

    summary_df = pd.DataFrame(
        summaries
    )


    summary_path = os.path.join(
        PLEURAL_DATASET,
        "segmentation_summary.csv"
    )


    summary_df.to_csv(
        summary_path,
        index=False
    )


    print()
    print("=" * 70)
    print("PLEURAL SEGMENTATION COMPLETED")
    print("=" * 70)


    print()
    print(
        summary_df.to_string(
            index=False
        )
    )


    total_recordings = int(
        summary_df[
            "recordings"
        ].sum()
    )


    total_verified = int(
        summary_df[
            "verified"
        ].sum()
    )


    total_failed = int(
        summary_df[
            "failed"
        ].sum()
    )


    total_segments = int(
        summary_df[
            "segments"
        ].sum()
    )


    print()
    print(
        "TOTAL RECORDINGS :",
        total_recordings
    )


    print(
        "TOTAL VERIFIED   :",
        total_verified
    )


    print(
        "TOTAL FAILED     :",
        total_failed
    )


    print(
        "TOTAL SEGMENTS   :",
        total_segments
    )


    print()
    print(
        "Summary saved:"
    )


    print(
        summary_path
    )


    # ========================================================
    # FINAL CHECK
    # ========================================================

    if (

        total_recordings == 185

        and

        total_verified == 185

        and

        total_failed == 0

    ):

        print()
        print(
            "ALL 185 RECORDINGS VERIFIED SUCCESSFULLY."
        )


        print(
            "ALL AUDIO SEGMENTS CREATED SUCCESSFULLY."
        )


        print()
        print(
            "NEXT STEP: LOG-MEL FEATURE EXTRACTION."
        )


    else:

        print()
        print(
            "WARNING:"
        )


        print(
            "Not all recordings were processed."
        )


        print(
            "DO NOT START FEATURE EXTRACTION YET."
        )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()