
from pathlib import Path
import json
import random
import shutil

import cv2
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "data/application_testing"
REPORTS = ROOT / "reports/application_testing"

VALIDATION_CSV = (
    ROOT / "data/processed/v3/splits/validation_encoded.csv"
)

UNSEEN_SOURCE = ROOT / "data/raw/s24"

SEED = 42
SAMPLES_PER_GROUP = 10


COMMANDS = {
    "b": "bin",
    "l": "lay",
    "p": "place",
    "s": "set",
}

COLOURS = {
    "b": "blue",
    "g": "green",
    "r": "red",
    "w": "white",
}

PREPOSITIONS = {
    "a": "at",
    "b": "by",
    "i": "in",
    "w": "with",
}

DIGITS = {
    "z": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

ADVERBS = {
    "a": "again",
    "n": "now",
    "p": "please",
    "s": "soon",
}


def decode_grid_filename(filename):
    code = Path(filename).stem.lower()

    if len(code) != 6:
        raise ValueError(f"Invalid GRID filename: {filename}")

    if code[3] not in "abcdefghijklmnopqrstuvxyz":
        raise ValueError(f"Invalid GRID letter: {filename}")

    return " ".join([
        COMMANDS[code[0]],
        COLOURS[code[1]],
        PREPOSITIONS[code[2]],
        code[3],
        DIGITS[code[4]],
        ADVERBS[code[5]],
    ])


def create_directories():
    for category in [
        "validation",
        "unseen",
        "personal",
        "invalid",
    ]:
        (OUTPUT / category).mkdir(
            parents=True,
            exist_ok=True,
        )

    REPORTS.mkdir(parents=True, exist_ok=True)


def prepare_validation():
    df = pd.read_csv(VALIDATION_CSV)

    assert set(df["speaker_id"]) == {"s5"}

    samples = df.sample(
        n=SAMPLES_PER_GROUP,
        random_state=SEED,
    )

    records = []

    for _, row in samples.iterrows():
        source = Path(row["video_path"])

        if not source.is_absolute():
            source = ROOT / source

        if not source.exists():
            raise FileNotFoundError(source)

        destination = (
            OUTPUT / "validation" / f"s5_{source.name}"
        )

        shutil.copy2(source, destination)

        records.append({
            "category": "validation",
            "speaker_id": "s5",
            "filename": destination.name,
            "video_path": str(destination.relative_to(ROOT)),
            "actual_transcript": row["transcript"],
            "expected_status": "success",
            "used_for_training": False,
            "used_for_validation": True,
        })

    return records


def prepare_unseen():
    videos = sorted(UNSEEN_SOURCE.rglob("*.mpg"))

    if len(videos) < SAMPLES_PER_GROUP:
        raise RuntimeError(
            "Not enough S24 videos. Download speaker S24 first."
        )

    rng = random.Random(SEED)
    selected = rng.sample(videos, SAMPLES_PER_GROUP)

    records = []

    for source in selected:
        destination = (
            OUTPUT / "unseen" / f"s24_{source.name}"
        )

        shutil.copy2(source, destination)

        records.append({
            "category": "unseen",
            "speaker_id": "s24",
            "filename": destination.name,
            "video_path": str(destination.relative_to(ROOT)),
            "actual_transcript": decode_grid_filename(source.name),
            "expected_status": "success",
            "used_for_training": False,
            "used_for_validation": False,
        })

    return records


def create_synthetic_video(path, duration):
    fps = 25
    width, height = 360, 288

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError(f"Cannot create video: {path}")

    try:
        for i in range(int(duration * fps)):
            frame = np.zeros(
                (height, width, 3),
                dtype=np.uint8,
            )

            cv2.putText(
                frame,
                "LipSpeak Test",
                (40, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            writer.write(frame)

    finally:
        writer.release()

    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"Video creation failed: {path}")


def prepare_invalid():
    folder = OUTPUT / "invalid"

    empty = folder / "empty.mp4"
    empty.write_bytes(b"")

    corrupted = folder / "corrupted.mp4"
    corrupted.write_bytes(b"This is not a valid video file.")

    unsupported = folder / "unsupported.txt"
    unsupported.write_text("Unsupported input format.")

    no_face = folder / "no_face.mp4"
    create_synthetic_video(no_face, duration=3)

    long_video = folder / "excessive_duration.mp4"
    create_synthetic_video(long_video, duration=8)

    test_cases = [
        (empty, "Empty video file"),
        (corrupted, "Corrupted video"),
        (unsupported, "Unsupported file format"),
        (no_face, "No detectable face"),
        (long_video, "Duration exceeds allowed limit"),
    ]

    records = []

    for path, reason in test_cases:
        records.append({
            "category": "invalid",
            "speaker_id": None,
            "filename": path.name,
            "video_path": str(path.relative_to(ROOT)),
            "actual_transcript": None,
            "expected_status": "rejected",
            "expected_reason": reason,
            "used_for_training": False,
            "used_for_validation": False,
        })

    return records


def main():
    create_directories()

    records = (
        prepare_validation()
        + prepare_unseen()
        + prepare_invalid()
    )

    df = pd.DataFrame(records)

    df["local_prediction"] = ""
    df["cloud_prediction"] = ""
    df["cloud_latency_ms"] = np.nan
    df["actual_status"] = ""
    df["test_passed"] = ""

    manifest_path = REPORTS / "test_manifest.csv"

    df.to_csv(manifest_path, index=False)

    summary = {
        "project": "LipSpeak AI",
        "phase": "17.1",
        "seed": SEED,
        "total_prepared_samples": len(df),
        "validation_samples": 10,
        "unseen_samples": 10,
        "invalid_samples": 5,
        "personal_samples_pending": 3,
        "validation_speaker": "s5",
        "unseen_speaker": "s24",
        "held_out_test_speaker": "s6",
        "held_out_test_loaded": False,
        "model_retrained": False,
        "dataset_preparation_passed": True,
    }

    with open(
        REPORTS / "test_data_summary.json",
        "w",
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 60)
    print("LIPSPEAK AI - APPLICATION TEST DATA")
    print("=" * 60)

    print(df[
        [
            "category",
            "filename",
            "actual_transcript",
            "expected_status",
        ]
    ].to_string(index=False))

    print("\nSUMMARY")
    print(json.dumps(summary, indent=4))

    print(f"\nManifest saved: {manifest_path}")
    print("\nPHASE 17.1 AUTOMATED PREPARATION COMPLETED")


if __name__ == "__main__":
    main()
