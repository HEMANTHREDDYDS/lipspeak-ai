
from pathlib import Path
import re

import cv2
import pandas as pd
from tqdm import tqdm

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Corrected video-to-alignment mapping
SPEAKER_MAPPING = {
    "s1": "s1",
    "s2": "s2",
    "s3": "s3",
    "s4": "s4",
    "s5": "s6",
    "s6": "s5"
}


def get_speaker(path):

    for part in reversed(path.parts):

        match = re.fullmatch(
            r"s(\d+)(?:\.align)?",
            part.lower()
        )

        if match:
            return f"s{int(match.group(1))}"

    return None


def read_transcript(path):

    words = []

    for line in path.read_text().splitlines():

        parts = line.strip().split()

        if len(parts) == 3:

            word = parts[2].lower()

            if word not in {"sil", "sp"}:
                words.append(word)

    return " ".join(words)


def main():

    videos = sorted(
        video
        for speaker in range(1, 7)
        for video in (
            RAW_DIR / f"s{speaker}"
        ).rglob("*.mpg")
        if not video.name.startswith("._")
    )

    alignments = list(
        (RAW_DIR / "alignments").rglob("*.align")
    )

    alignment_map = {
        (get_speaker(path), path.stem): path
        for path in alignments
        if get_speaker(path) is not None
        and not path.name.startswith("._")
    }

    print("Videos found:", len(videos))
    print("Alignments found:", len(alignments))

    if not videos:
        raise RuntimeError("No videos found.")

    records = []

    for video in tqdm(
        videos,
        desc="Validating videos"
    ):

        speaker = get_speaker(video)

        # Apply corrected mapping
        alignment_speaker = SPEAKER_MAPPING[speaker]

        alignment = alignment_map.get(
            (alignment_speaker, video.stem)
        )

        transcript = (
            read_transcript(alignment)
            if alignment else ""
        )

        cap = cv2.VideoCapture(str(video))

        fps = cap.get(cv2.CAP_PROP_FPS)

        frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        success, _ = cap.read()

        cap.release()

        valid = (
            success
            and alignment is not None
            and fps > 0
            and frames > 0
            and len(transcript.split()) == 6
        )

        records.append({
            "video_id": video.stem,
            "speaker_id": speaker,
            "alignment_speaker_id": alignment_speaker,
            "video_path": str(video),
            "alignment_path": (
                str(alignment) if alignment else ""
            ),
            "transcript": transcript,
            "word_count": len(transcript.split()),
            "fps": fps,
            "frame_count": frames,
            "width": width,
            "height": height,
            "duration": frames / fps if fps > 0 else 0,
            "has_alignment": alignment is not None,
            "is_valid": valid
        })

    df = pd.DataFrame(records)

    valid_df = df[df["is_valid"]].copy()

    invalid_df = df[~df["is_valid"]].copy()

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

    print("\n========== VALIDATION SUMMARY ==========")

    print("Total videos:", len(df))
    print("Valid samples:", len(valid_df))
    print("Invalid samples:", len(invalid_df))

    print(
        "Missing alignments:",
        (~df["has_alignment"]).sum()
    )

    print(
        f"Validation success rate: "
        f"{len(valid_df) / len(df) * 100:.2f}%"
    )

    print("\nVideos per speaker:")

    print(
        valid_df["speaker_id"]
        .value_counts()
        .sort_index()
    )

    print("\nSample transcripts:")

    print(
        valid_df[
            ["speaker_id", "transcript"]
        ].head(10)
    )

    if valid_df.empty:
        raise RuntimeError("No valid samples.")

    print("\nValidation completed successfully!")


if __name__ == "__main__":
    main()

