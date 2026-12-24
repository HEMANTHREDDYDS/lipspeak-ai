
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from lipspeak.extract_mouth import (
    create_detector,
    process_video,
    TARGET_FRAMES,
    TARGET_HEIGHT,
    TARGET_WIDTH,
    MIN_DETECTION_RATE
)


# ==========================================
# CONFIGURATION
# ==========================================

METADATA_PATH = Path(
    "data/processed/v2/validated_dataset.csv"
)

V1_ROI_DIR = Path(
    "data/processed/mouth_rois"
)

V2_ROI_DIR = Path(
    "data/processed/v2/mouth_rois"
)

V1_METADATA_PATH = Path(
    "data/processed/mouth_dataset.csv"
)

V1_FAILURES_PATH = Path(
    "data/processed/mouth_failures.csv"
)

OUTPUT_DIR = Path(
    "data/processed/v2"
)

REPORT_DIR = Path(
    "reports/v2/extraction"
)

EXPECTED_SHAPE = (
    TARGET_FRAMES,
    TARGET_HEIGHT,
    TARGET_WIDTH,
    1
)

V1_SPEAKERS = {
    "s1", "s2", "s3",
    "s4", "s5", "s6"
}

V2_ROI_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# VALIDATE TENSOR CONTENTS
# ==========================================

def validate_tensor(frames, detection_rate):

    if frames.shape != EXPECTED_SHAPE:

        raise ValueError(
            f"Invalid tensor shape: {frames.shape}"
        )

    if frames.dtype != np.uint8:

        raise ValueError(
            f"Invalid tensor dtype: {frames.dtype}"
        )

    if not np.isfinite(detection_rate):

        raise ValueError(
            "Non-finite detection rate"
        )

    if not MIN_DETECTION_RATE <= detection_rate <= 1.0:

        raise ValueError(
            f"Invalid detection rate: {detection_rate}"
        )

    if frames.min() == frames.max():

        raise ValueError(
            "Constant pixel tensor"
        )


# ==========================================
# VALIDATE CACHED NPZ FILE
# ==========================================

def validate_cached_tensor(path):

    with np.load(
        path,
        allow_pickle=False
    ) as saved:

        frames = saved["frames"]

        detection_rate = float(
            saved["detection_rate"]
        )

        validate_tensor(
            frames,
            detection_rate
        )

    return detection_rate


# ==========================================
# ATOMIC TENSOR SAVING
# ==========================================

def save_tensor(
    output_path,
    frames,
    detection_rate
):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = output_path.with_suffix(
        ".tmp.npz"
    )

    np.savez_compressed(
        temporary_path,
        frames=frames,
        detection_rate=detection_rate
    )

    validate_cached_tensor(
        temporary_path
    )

    temporary_path.replace(
        output_path
    )


# ==========================================
# LOAD V1 METADATA
# ==========================================

def load_v1_metadata():

    df = pd.read_csv(
        V1_METADATA_PATH
    )

    if df.duplicated(
        ["speaker_id", "video_id"]
    ).any():

        raise RuntimeError(
            "Duplicate V1 metadata records."
        )

    return {
        (row.speaker_id, row.video_id): row
        for row in df.itertuples(index=False)
    }


# ==========================================
# LOAD PREVIOUS FAILURES
# ==========================================

def load_v1_failures():

    if not V1_FAILURES_PATH.exists():

        return {}

    df = pd.read_csv(
        V1_FAILURES_PATH
    )

    return {
        (row.speaker_id, row.video_id): row.error
        for row in df.itertuples(index=False)
    }


# ==========================================
# CHECK V1 METADATA CONSISTENCY
# ==========================================

def verify_v1_record(row, old_record):

    if row.transcript != old_record.transcript:

        raise ValueError(
            "V1 and V2 transcript mismatch"
        )

    if (
        row.alignment_speaker_id
        != old_record.alignment_speaker_id
    ):

        raise ValueError(
            "V1 and V2 alignment speaker mismatch"
        )

    if (
        Path(row.video_path).resolve()
        != Path(old_record.video_path).resolve()
    ):

        raise ValueError(
            "V1 and V2 video path mismatch"
        )


# ==========================================
# PROCESS INDIVIDUAL VIDEO
# ==========================================

def extract_sample(
    row,
    detector,
    v1_metadata,
    v1_failures
):

    key = (
        row.speaker_id,
        row.video_id
    )

    v1_path = (
        V1_ROI_DIR
        / row.speaker_id
        / f"{row.video_id}.npz"
    )

    v2_path = (
        V2_ROI_DIR
        / row.speaker_id
        / f"{row.video_id}.npz"
    )

    # --------------------------------------
    # 1. REUSE EXISTING V1 TENSOR
    # --------------------------------------

    if key in v1_metadata:

        old_record = v1_metadata[key]

        verify_v1_record(
            row,
            old_record
        )

        if v1_path.exists():

            try:

                detection_rate = (
                    validate_cached_tensor(
                        v1_path
                    )
                )

                return (
                    v1_path,
                    detection_rate,
                    "reused_v1"
                )

            except Exception:

                # Do not overwrite the V1 tensor.
                # Rebuild it inside the V2 directory.
                pass

    # --------------------------------------
    # 2. PRESERVE KNOWN V1 FAILURES
    # --------------------------------------

    if key in v1_failures:

        raise ValueError(
            "Previous V1 failure: "
            + str(v1_failures[key])
        )

    # --------------------------------------
    # 3. REUSE EXISTING V2 TENSOR
    # --------------------------------------

    if v2_path.exists():

        try:

            detection_rate = (
                validate_cached_tensor(
                    v2_path
                )
            )

            return (
                v2_path,
                detection_rate,
                "reused_v2"
            )

        except Exception:

            # Invalid V2 cache will be rebuilt.
            pass

    # --------------------------------------
    # 4. EXTRACT NEW MOUTH TENSOR
    # --------------------------------------

    frames, detection_rate = process_video(
        row.video_path,
        detector
    )

    detection_rate = float(
        detection_rate
    )

    validate_tensor(
        frames,
        detection_rate
    )

    save_tensor(
        v2_path,
        frames,
        detection_rate
    )

    return (
        v2_path,
        detection_rate,
        "newly_extracted"
    )


# ==========================================
# MAIN EXTRACTION PIPELINE
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run a pilot on new speakers"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:

        parser.error(
            "--limit must be positive"
        )

    start_time = time.perf_counter()

    print("\n====================================")

    print("LIPSPEAK AI V2 - MOUTH EXTRACTION")

    print("====================================")

    # --------------------------------------
    # 1. LOAD VALIDATED METADATA
    # --------------------------------------

    df = pd.read_csv(
        METADATA_PATH
    )

    if len(df) != 22000:

        raise RuntimeError(
            f"Expected 22000 validated videos, "
            f"found {len(df)}."
        )

    if df.duplicated(
        ["speaker_id", "video_id"]
    ).any():

        raise RuntimeError(
            "Duplicate V2 sample identifiers."
        )

    v1_metadata = load_v1_metadata()

    v1_failures = load_v1_failures()

    print(
        "Validated videos:",
        len(df)
    )

    print(
        "Existing V1 metadata records:",
        len(v1_metadata)
    )

    print(
        "Previous V1 failures:",
        len(v1_failures)
    )

    # --------------------------------------
    # 2. PILOT MODE
    # --------------------------------------

    if args.limit is not None:

        df = df[
            ~df["speaker_id"].isin(
                V1_SPEAKERS
            )
        ]

        df = df.sample(
            n=min(args.limit, len(df)),
            random_state=42
        )

        print(
            "\nPilot mode:",
            len(df),
            "new videos"
        )

    else:

        print(
            "\nFull extraction mode"
        )

    # --------------------------------------
    # 3. INITIALIZE TRACKING
    # --------------------------------------

    records = []

    failures = []

    counters = {
        "reused_v1": 0,
        "reused_v2": 0,
        "newly_extracted": 0
    }

    # --------------------------------------
    # 4. PROCESS VIDEOS
    # --------------------------------------

    with create_detector() as detector:

        progress = tqdm(
            df.itertuples(index=False),
            total=len(df),
            desc="Extracting V2 mouth regions",
            unit="video"
        )

        for row in progress:

            try:

                (
                    roi_path,
                    detection_rate,
                    source
                ) = extract_sample(
                    row,
                    detector,
                    v1_metadata,
                    v1_failures
                )

                records.append({

                    **row._asdict(),

                    "roi_path": str(
                        roi_path
                    ),

                    "roi_frames": TARGET_FRAMES,

                    "roi_height": TARGET_HEIGHT,

                    "roi_width": TARGET_WIDTH,

                    "detection_rate": detection_rate,

                    "extraction_source": source
                })

                counters[source] += 1

            except Exception as error:

                failures.append({

                    "speaker_id": row.speaker_id,

                    "video_id": row.video_id,

                    "video_path": row.video_path,

                    "error": str(error)
                })

            progress.set_postfix({

                "V1": counters["reused_v1"],

                "V2": counters["reused_v2"],

                "New": counters["newly_extracted"],

                "Failed": len(failures)
            })

    # --------------------------------------
    # 5. BUILD OUTPUT DATAFRAMES
    # --------------------------------------

    output_columns = list(df.columns) + [

        "roi_path",

        "roi_frames",

        "roi_height",

        "roi_width",

        "detection_rate",

        "extraction_source"
    ]

    processed = pd.DataFrame(
        records,
        columns=output_columns
    )

    failed = pd.DataFrame(
        failures,
        columns=[
            "speaker_id",
            "video_id",
            "video_path",
            "error"
        ]
    )

    if len(processed) + len(failed) != len(df):

        raise RuntimeError(
            "Processed sample count mismatch."
        )

    # --------------------------------------
    # 6. SAVE DATASET OUTPUTS
    # --------------------------------------

    prefix = (
        "pilot_"
        if args.limit is not None
        else ""
    )

    processed.to_csv(

        OUTPUT_DIR
        / f"{prefix}mouth_dataset.csv",

        index=False
    )

    processed.to_parquet(

        OUTPUT_DIR
        / f"{prefix}mouth_dataset.parquet",

        index=False
    )

    failed.to_csv(

        OUTPUT_DIR
        / f"{prefix}mouth_failures.csv",

        index=False
    )

    # --------------------------------------
    # 7. CALCULATE SUMMARY METRICS
    # --------------------------------------

    elapsed = (
        time.perf_counter()
        - start_time
    )

    speaker_distribution = {

        str(speaker): int(count)

        for speaker, count in (
            processed.groupby("speaker_id")
            .size()
            .items()
        )
    }

    summary = {

        "dataset_version": "v2",

        "mode": (
            "pilot"
            if args.limit is not None
            else "full"
        ),

        "total_videos": len(df),

        "successful": len(processed),

        "failed": len(failed),

        "reused_v1": counters["reused_v1"],

        "reused_v2": counters["reused_v2"],

        "newly_extracted": counters[
            "newly_extracted"
        ],

        "success_rate": (
            len(processed) / len(df)
        ),

        "average_detection_rate": (
            float(
                processed["detection_rate"].mean()
            )
            if not processed.empty
            else None
        ),

        "minimum_detection_rate": (
            float(
                processed["detection_rate"].min()
            )
            if not processed.empty
            else None
        ),

        "tensor_shape": list(
            EXPECTED_SHAPE
        ),

        "tensor_dtype": "uint8",

        "total_speakers": int(
            processed["speaker_id"].nunique()
        ),

        "speaker_distribution": (
            speaker_distribution
        ),

        "elapsed_seconds": elapsed,

        "elapsed_minutes": elapsed / 60,

        "samples_per_second": (
            len(df) / elapsed
        )
    }

    # --------------------------------------
    # 8. SAVE EXTRACTION SUMMARY
    # --------------------------------------

    summary_path = (

        REPORT_DIR

        / f"{prefix}extraction_summary.json"
    )

    with open(
        summary_path,
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # --------------------------------------
    # 9. DISPLAY FINAL RESULTS
    # --------------------------------------

    print(
        "\n========== EXTRACTION SUMMARY =========="
    )

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print(
        "\nDataset saved to:",
        OUTPUT_DIR
    )

    print(
        "Summary saved to:",
        summary_path
    )

    print(
        "\nV2 mouth extraction completed."
    )

    if not failed.empty:

        print(
            "\nReview failed samples before training."
        )


if __name__ == "__main__":

    main()
