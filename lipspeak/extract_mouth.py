
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from tqdm import tqdm
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = Path(
    "models/pretrained/face_landmarker.task"
)

OUTPUT_DIR = Path(
    "data/processed/mouth_rois"
)

METADATA_PATH = Path(
    "data/processed/validated_dataset.csv"
)

TARGET_HEIGHT = 64
TARGET_WIDTH = 128
TARGET_FRAMES = 75

MIN_DETECTION_RATE = 0.80

LIP_LANDMARKS = [
    61, 146, 91, 181, 84,
    17, 314, 405, 321, 375,
    291, 308, 324, 318, 402,
    317, 14, 87, 178, 88,
    95, 185, 40, 39, 37,
    0, 267, 269, 270, 409,
    13, 78
]


def create_detector():

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5
    )

    return vision.FaceLandmarker.create_from_options(
        options
    )


def read_video(video_path):

    cap = cv2.VideoCapture(str(video_path))

    frames = []

    while True:

        success, frame = cap.read()

        if not success:
            break

        frames.append(frame)

    cap.release()

    return frames


def detect_mouth(frame, detector):

    height, width = frame.shape[:2]

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect(mp_image)

    if not result.face_landmarks:
        return None

    landmarks = result.face_landmarks[0]

    points = np.array([
        [
            landmarks[index].x * width,
            landmarks[index].y * height
        ]
        for index in LIP_LANDMARKS
    ])

    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)

    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2

    mouth_width = x_max - x_min
    mouth_height = y_max - y_min

    return [
        center_x,
        center_y,
        mouth_width,
        mouth_height
    ]


def interpolate_landmarks(detections):

    valid_indices = [
        i for i, item in enumerate(detections)
        if item is not None
    ]

    if not valid_indices:
        return None

    values = np.array([
        detections[i]
        for i in valid_indices
    ])

    all_indices = np.arange(len(detections))

    interpolated = np.column_stack([
        np.interp(
            all_indices,
            valid_indices,
            values[:, column]
        )
        for column in range(4)
    ])

    return interpolated


def smooth_coordinates(coordinates):

    smoothed = coordinates.copy()

    for i in range(len(coordinates)):

        start = max(0, i - 2)
        end = min(len(coordinates), i + 3)

        smoothed[i, :2] = np.mean(
            coordinates[start:end, :2],
            axis=0
        )

    return smoothed


def crop_mouth(frame, coordinates, crop_width):

    center_x, center_y = coordinates[:2]

    crop_height = crop_width / 2

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    crop = cv2.getRectSubPix(
        gray,
        (
            max(2, int(crop_width)),
            max(2, int(crop_height))
        ),
        (float(center_x), float(center_y))
    )

    resized = cv2.resize(
        crop,
        (TARGET_WIDTH, TARGET_HEIGHT),
        interpolation=cv2.INTER_LINEAR
    )

    return resized


def process_video(video_path, detector):

    frames = read_video(video_path)

    if not frames:
        raise ValueError("Unable to decode video")

    detections = [
        detect_mouth(frame, detector)
        for frame in frames
    ]

    detected_count = sum(
        item is not None
        for item in detections
    )

    detection_rate = (
        detected_count / len(frames)
    )

    if detection_rate < MIN_DETECTION_RATE:
        raise ValueError(
            f"Low detection rate: "
            f"{detection_rate:.2%}"
        )

    coordinates = interpolate_landmarks(
        detections
    )

    coordinates = smooth_coordinates(
        coordinates
    )

    # Stable crop size across the video.
    # Avoid unnecessary frame-to-frame zooming.

    crop_width = max(
        np.percentile(coordinates[:, 2], 95) * 1.8,
        np.percentile(coordinates[:, 3], 95) * 3.0
    )

    crops = [
        crop_mouth(
            frame,
            coordinates[i],
            crop_width
        )
        for i, frame in enumerate(frames)
    ]

    # Normalize temporal length to 75 frames.

    indices = np.linspace(
        0,
        len(crops) - 1,
        TARGET_FRAMES
    ).round().astype(int)

    video_array = np.stack([
        crops[i] for i in indices
    ])

    # Add grayscale channel dimension.

    video_array = np.expand_dims(
        video_array,
        axis=-1
    ).astype(np.uint8)

    return video_array, detection_rate


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(METADATA_PATH)

    if args.limit is not None:

        df = df.sample(
            n=min(args.limit, len(df)),
            random_state=42
        )

    records = []
    failures = []

    with create_detector() as detector:

        for row in tqdm(
            df.itertuples(index=False),
            total=len(df),
            desc="Extracting mouth regions"
        ):

            speaker_dir = (
                OUTPUT_DIR / row.speaker_id
            )

            speaker_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            output_path = (
                speaker_dir /
                f"{row.video_id}.npz"
            )

            try:

                if output_path.exists():

                    with np.load(output_path) as saved:

                        detection_rate = float(
                            saved["detection_rate"]
                        )

                        if saved["frames"].shape != (
                            75, 64, 128, 1
                        ):
                            raise ValueError(
                                "Invalid cached tensor shape"
                            )

                else:

                    video, detection_rate = process_video(
                        row.video_path,
                        detector
                    )

                    np.savez_compressed(
                        output_path,
                        frames=video,
                        detection_rate=detection_rate
                    )

                records.append({
                    **row._asdict(),
                    "roi_path": str(output_path),
                    "roi_frames": TARGET_FRAMES,
                    "roi_height": TARGET_HEIGHT,
                    "roi_width": TARGET_WIDTH,
                    "detection_rate": detection_rate
                })

            except Exception as error:

                failures.append({
                    "speaker_id": row.speaker_id,
                    "video_id": row.video_id,
                    "video_path": row.video_path,
                    "error": str(error)
                })

    processed = pd.DataFrame(records)

    failed = pd.DataFrame(
        failures,
        columns=[
            "speaker_id",
            "video_id",
            "video_path",
            "error"
        ]
    )

    prefix = "pilot_" if args.limit else ""

    processed.to_csv(
        f"data/processed/{prefix}mouth_dataset.csv",
        index=False
    )

    failed.to_csv(
        f"data/processed/{prefix}mouth_failures.csv",
        index=False
    )

    print("\n========== PREPROCESSING SUMMARY ==========")

    print("Total videos:", len(df))
    print("Successful:", len(processed))
    print("Failed:", len(failed))

    if not processed.empty:

        print(
            "Average landmark detection rate:",
            f"{processed['detection_rate'].mean():.2%}"
        )

        print(
            "Success rate:",
            f"{len(processed) / len(df):.2%}"
        )

    print("\nMouth extraction completed!")


if __name__ == "__main__":
    main()
