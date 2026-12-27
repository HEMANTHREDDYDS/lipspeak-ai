
import math
from pathlib import Path

import cv2

from production.config import (
    SUPPORTED_EXTENSIONS,
    MAX_FILE_SIZE_MB,
    MIN_DURATION_SECONDS,
    MAX_DURATION_SECONDS,
    MIN_VIDEO_WIDTH,
    MIN_VIDEO_HEIGHT,
    MAX_VIDEO_WIDTH,
    MAX_VIDEO_HEIGHT,
    MAX_DECODED_FRAMES,
    MAX_DECODED_BYTES
)


class VideoValidationError(ValueError):

    pass


def validate_video(video_path):

    path = Path(video_path).expanduser().resolve()

    if not path.is_file():

        raise VideoValidationError(
            f"Video not found: {path}"
        )

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:

        raise VideoValidationError(
            f"Unsupported video format: {path.suffix}"
        )

    file_size_mb = path.stat().st_size / (1024 ** 2)

    if file_size_mb <= 0:

        raise VideoValidationError("Video file is empty.")

    if file_size_mb > MAX_FILE_SIZE_MB:

        raise VideoValidationError(
            f"Video exceeds {MAX_FILE_SIZE_MB} MB."
        )

    cap = cv2.VideoCapture(str(path))

    try:

        if not cap.isOpened():

            raise VideoValidationError(
                "Unable to open video."
            )

        fps = float(cap.get(cv2.CAP_PROP_FPS))

        if not math.isfinite(fps) or fps <= 0:

            raise VideoValidationError(
                "Invalid video frame rate."
            )

        frame_count = 0
        decoded_bytes = 0
        width = None
        height = None

        while True:

            success, frame = cap.read()

            if not success:
                break

            if frame is None or frame.size == 0:

                raise VideoValidationError(
                    "Invalid decoded frame."
                )

            current_height, current_width = frame.shape[:2]

            if not (
                MIN_VIDEO_WIDTH
                <= current_width
                <= MAX_VIDEO_WIDTH
            ):

                raise VideoValidationError(
                    "Unsupported video width."
                )

            if not (
                MIN_VIDEO_HEIGHT
                <= current_height
                <= MAX_VIDEO_HEIGHT
            ):

                raise VideoValidationError(
                    "Unsupported video height."
                )

            if width is None:

                width = current_width
                height = current_height

            elif (
                width != current_width
                or height != current_height
            ):

                raise VideoValidationError(
                    "Changing frame dimensions are unsupported."
                )

            frame_count += 1
            decoded_bytes += frame.nbytes

            if frame_count > MAX_DECODED_FRAMES:

                raise VideoValidationError(
                    "Too many decoded frames."
                )

            if decoded_bytes > MAX_DECODED_BYTES:

                raise VideoValidationError(
                    "Decoded video exceeds memory limit."
                )

            if frame_count / fps > MAX_DURATION_SECONDS:

                raise VideoValidationError(
                    "Video duration exceeds allowed limit."
                )

    finally:

        cap.release()

    if frame_count == 0:

        raise VideoValidationError(
            "No readable video frames."
        )

    duration = frame_count / fps

    if duration < MIN_DURATION_SECONDS:

        raise VideoValidationError(
            "Video duration is too short."
        )

    warnings = []

    if not 2.5 <= duration <= 3.5:

        warnings.append(
            "Video duration differs from typical GRID clips."
        )

    if not 20 <= fps <= 30:

        warnings.append(
            "Frame rate differs from typical training videos."
        )

    return {

        "filename": path.name,

        "format": path.suffix.lower(),

        "file_size_mb": round(file_size_mb, 4),

        "width": width,

        "height": height,

        "fps": round(fps, 4),

        "frame_count": frame_count,

        "duration_seconds": round(duration, 4),

        "warnings": warnings,

        "validation_passed": True
    }
