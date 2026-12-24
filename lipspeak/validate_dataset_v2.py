
import json
from pathlib import Path

import cv2
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm

from lipspeak.audit_alignments import (
    get_speaker,
    read_transcript,
    filename_matches_transcript
)

from lipspeak.grid_grammar import is_valid_sentence


# ==========================================
# CONFIGURATION
# ==========================================

RAW_DIR = Path("data/raw")

OUTPUT_DIR = Path("data/processed/v2")

REPORT_DIR = Path("reports/v2/validation")

FIGURE_DIR = Path("reports/v2/figures")

MAPPING_PATH = Path(
    "reports/alignment_audit/speaker_mapping.json"
)

AUDIT_PATH = Path(
    "reports/alignment_audit/alignment_audit_summary.json"
)

EXPECTED_VIDEOS = 22000

EXPECTED_SPEAKERS = 22

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD APPROVED SPEAKER MAPPING
# ==========================================

def load_speaker_mapping():

    if not MAPPING_PATH.exists():
        raise FileNotFoundError(
            "Speaker mapping not found. "
            "Complete the alignment audit first."
        )

    with open(AUDIT_PATH) as file:
        audit = json.load(file)

    if not audit["audit_passed"]:
        raise RuntimeError(
            "Alignment audit has not passed."
        )

    with open(MAPPING_PATH) as file:
        mapping = json.load(file)

    if len(mapping) != EXPECTED_SPEAKERS:
        raise RuntimeError(
            "Unexpected number of speaker mappings."
        )

    if len(set(mapping.values())) != len(mapping):
        raise RuntimeError(
            "Duplicate alignment speaker mapping."
        )

    if mapping != audit["speaker_mapping"]:
        raise RuntimeError(
            "Mapping differs from approved audit."
        )

    return mapping


# ==========================================
# DISCOVER VIDEOS
# ==========================================

def discover_videos(mapping):

    videos = []

    for speaker in sorted(
        mapping,
        key=lambda value: int(value[1:])
    ):

        speaker_dir = RAW_DIR / speaker

        if not speaker_dir.exists():
            raise FileNotFoundError(
                f"Missing speaker folder: {speaker_dir}"
            )

        speaker_videos = sorted(
            path
            for path in speaker_dir.rglob("*.mpg")
            if not path.name.startswith("._")
        )

        print(
            f"{speaker}: {len(speaker_videos)} videos"
        )

        if len(speaker_videos) != 1000:
            raise RuntimeError(
                f"Unexpected video count for {speaker}"
            )

        videos.extend(speaker_videos)

    if len(videos) != EXPECTED_VIDEOS:
        raise RuntimeError(
            f"Expected {EXPECTED_VIDEOS} videos, "
            f"found {len(videos)}."
        )

    return videos


# ==========================================
# BUILD ALIGNMENT LOOKUP
# ==========================================

def build_alignment_lookup():

    lookup = {}

    alignment_dir = RAW_DIR / "alignments"

    for path in alignment_dir.rglob("*.align"):

        if path.name.startswith("._"):
            continue

        speaker = get_speaker(path)

        if speaker is None:
            continue

        key = (speaker, path.stem)

        if key in lookup:
            raise RuntimeError(
                f"Duplicate alignment: {key}"
            )

        lookup[key] = path

    return lookup


# ==========================================
# EXTRACT VIDEO METADATA
# ==========================================

def inspect_video(video_path):

    cap = cv2.VideoCapture(str(video_path))

    try:

        opened = cap.isOpened()

        fps = float(
            cap.get(cv2.CAP_PROP_FPS)
        )

        frame_count = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        success, frame = cap.read()

        readable = (
            opened
            and success
            and frame is not None
        )

    finally:

        cap.release()

    duration = (
        frame_count / fps
        if fps > 0
        else 0
    )

    return {
        "readable": bool(readable),
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration": duration
    }


# ==========================================
# VALIDATE INDIVIDUAL SAMPLE
# ==========================================

def validate_sample(
    video,
    mapping,
    alignment_lookup
):

    speaker = get_speaker(video)

    video_id = video.stem

    alignment_speaker = mapping[speaker]

    alignment = alignment_lookup.get(
        (alignment_speaker, video_id)
    )

    errors = []

    transcript = ""

    if alignment is None:

        errors.append("Missing alignment")

    else:

        try:

            transcript = read_transcript(
                alignment
            )

        except (OSError, UnicodeError) as error:

            errors.append(
                f"Alignment read error: {error}"
            )

    words = transcript.split()

    if len(words) != 6:

        errors.append(
            "Incorrect transcript word count"
        )

    if not is_valid_sentence(transcript):

        errors.append(
            "Invalid GRID grammar"
        )

    if not filename_matches_transcript(
        video_id,
        transcript
    ):

        errors.append(
            "Filename/transcript mismatch"
        )

    metadata = inspect_video(video)

    if not metadata["readable"]:

        errors.append(
            "Unreadable video"
        )

    if metadata["fps"] <= 0:

        errors.append(
            "Invalid frame rate"
        )

    if metadata["frame_count"] <= 0:

        errors.append(
            "Invalid frame count"
        )

    if (
        metadata["width"] <= 0
        or metadata["height"] <= 0
    ):

        errors.append(
            "Invalid video resolution"
        )

    return {

        "video_id": video_id,

        "speaker_id": speaker,

        "alignment_speaker_id": alignment_speaker,

        "video_path": str(video),

        "alignment_path": (
            str(alignment)
            if alignment is not None
            else ""
        ),

        "transcript": transcript,

        "word_count": len(words),

        "fps": metadata["fps"],

        "frame_count": metadata["frame_count"],

        "width": metadata["width"],

        "height": metadata["height"],

        "duration": metadata["duration"],

        "has_alignment": alignment is not None,

        "is_valid": len(errors) == 0,

        "validation_errors": "; ".join(errors)
    }


# ==========================================
# GENERATE VISUALIZATIONS
# ==========================================

def generate_figures(valid_df):

    speaker_counts = (
        valid_df.groupby("speaker_id")
        .size()
    )

    speaker_counts = speaker_counts.reindex(
        sorted(
            speaker_counts.index,
            key=lambda value: int(value[1:])
        )
    )

    plt.figure(figsize=(16, 6))

    speaker_counts.plot(
        kind="bar",
        color="steelblue"
    )

    plt.title(
        "LipSpeak AI V2 - Valid Videos by Speaker"
    )

    plt.xlabel("Speaker")

    plt.ylabel("Valid Videos")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "speaker_distribution.png",
        dpi=150
    )

    plt.close()

    # Video duration distribution

    plt.figure(figsize=(10, 5))

    plt.hist(
        valid_df["duration"],
        bins=30,
        color="steelblue",
        edgecolor="black"
    )

    plt.title(
        "LipSpeak AI V2 - Video Duration Distribution"
    )

    plt.xlabel("Duration (seconds)")

    plt.ylabel("Number of Videos")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "video_duration.png",
        dpi=150
    )

    plt.close()

    # Frame count distribution

    plt.figure(figsize=(10, 5))

    plt.hist(
        valid_df["frame_count"],
        bins=30,
        color="seagreen",
        edgecolor="black"
    )

    plt.title(
        "LipSpeak AI V2 - Frame Count Distribution"
    )

    plt.xlabel("Frames")

    plt.ylabel("Number of Videos")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "frame_distribution.png",
        dpi=150
    )

    plt.close()


# ==========================================
# MAIN VALIDATION PIPELINE
# ==========================================

def main():

    print("\n====================================")

    print("LIPSPEAK AI V2 - DATASET VALIDATION")

    print("====================================")

    # 1. Load approved mapping

    mapping = load_speaker_mapping()

    print(
        "\nApproved speaker mappings:",
        len(mapping)
    )

    # 2. Discover all videos

    videos = discover_videos(mapping)

    print(
        "\nTotal videos:",
        len(videos)
    )

    # 3. Build alignment lookup

    alignment_lookup = build_alignment_lookup()

    print(
        "Available alignments:",
        len(alignment_lookup)
    )

    # 4. Validate every video

    records = []

    for video in tqdm(
        videos,
        desc="Validating GRID V2 videos",
        unit="video"
    ):

        record = validate_sample(
            video,
            mapping,
            alignment_lookup
        )

        records.append(record)

    df = pd.DataFrame(records)

    # 5. Verify unique sample identifiers

    duplicates = int(
        df.duplicated(
            ["speaker_id", "video_id"]
        ).sum()
    )

    if duplicates > 0:

        raise RuntimeError(
            f"Found {duplicates} duplicate samples."
        )

    # 6. Separate valid and invalid videos

    valid_df = df[
        df["is_valid"]
    ].copy()

    invalid_df = df[
        ~df["is_valid"]
    ].copy()

    # 7. Save metadata

    df.to_csv(
        OUTPUT_DIR / "dataset_metadata.csv",
        index=False
    )

    valid_df.to_csv(
        OUTPUT_DIR / "validated_dataset.csv",
        index=False
    )

    valid_df.to_parquet(
        OUTPUT_DIR / "validated_dataset.parquet",
        index=False
    )

    invalid_df.to_csv(
        OUTPUT_DIR / "invalid_samples.csv",
        index=False
    )

    if valid_df.empty:

        raise RuntimeError(
            "No valid videos found."
        )

    # 8. Calculate speaker distribution

    speaker_distribution = {

        str(speaker): int(count)

        for speaker, count in (
            valid_df.groupby("speaker_id")
            .size()
            .items()
        )
    }

    # 9. Create vocabulary

    vocabulary = sorted({

        word

        for transcript in valid_df["transcript"]

        for word in transcript.split()
    })

    pd.DataFrame({
        "word": vocabulary
    }).to_csv(
        REPORT_DIR / "vocabulary.csv",
        index=False
    )

    # 10. Generate validation summary

    summary = {

        "dataset_version": "v2",

        "total_videos": len(df),

        "valid_videos": len(valid_df),

        "invalid_videos": len(invalid_df),

        "total_speakers": int(
            df["speaker_id"].nunique()
        ),

        "valid_speakers": int(
            valid_df["speaker_id"].nunique()
        ),

        "missing_alignments": int(
            (~df["has_alignment"]).sum()
        ),

        "duplicate_samples": duplicates,

        "validation_success_rate": float(
            len(valid_df) / len(df)
        ),

        "average_fps": float(
            valid_df["fps"].mean()
        ),

        "average_frame_count": float(
            valid_df["frame_count"].mean()
        ),

        "average_duration_seconds": float(
            valid_df["duration"].mean()
        ),

        "unique_words": len(vocabulary),

        "speaker_distribution": speaker_distribution,

        "validation_passed": (
            len(df) == EXPECTED_VIDEOS
            and len(invalid_df) == 0
            and duplicates == 0
            and valid_df["speaker_id"].nunique()
            == EXPECTED_SPEAKERS
        )
    }

    with open(
        REPORT_DIR / "validation_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # 11. Generate figures

    generate_figures(valid_df)

    # 12. Display results

    print("\n========== VALIDATION SUMMARY ==========")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\n========== SAMPLE TRANSCRIPTS ==========")

    print(
        valid_df[
            [
                "speaker_id",
                "alignment_speaker_id",
                "video_id",
                "transcript"
            ]
        ].sample(
            min(10, len(valid_df)),
            random_state=42
        ).to_string(index=False)
    )

    print("\nMetadata saved to:", OUTPUT_DIR)

    print("Reports saved to:", REPORT_DIR)

    print("Figures saved to:", FIGURE_DIR)

    if summary["validation_passed"]:

        print("\nV2 DATASET VALIDATION PASSED.")

    else:

        print(
            "\nValidation requires review. "
            "Check invalid_samples.csv."
        )


if __name__ == "__main__":

    main()
