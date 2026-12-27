
import time
import threading

import numpy as np
import torch

from lipspeak.extract_mouth import (
    create_detector,
    process_video
)

from production.config import (
    EXPECTED_ROI_SHAPE,
    EXPECTED_INPUT_SHAPE,
    MIN_DETECTION_RATE,
    FACE_MODEL_PATH
)

from production.video_validator import validate_video


def normalize_roi(frames):

    if frames.shape != EXPECTED_ROI_SHAPE:

        raise ValueError(
            f"Unexpected ROI shape: {frames.shape}"
        )

    if frames.dtype != np.uint8:

        raise ValueError(
            f"Unexpected ROI dtype: {frames.dtype}"
        )

    if frames.max() == frames.min():

        raise ValueError(
            "Mouth ROI contains constant pixel values."
        )

    # THWC -> CTHW.
    video = torch.from_numpy(
        frames.copy()
    ).float()

    video = video.permute(
        3, 0, 1, 2
    ).contiguous()

    # Exact training normalization.
    video = video / 255.0

    video = (video - 0.5) / 0.5

    # Add batch dimension.
    video = video.unsqueeze(0).contiguous()

    if tuple(video.shape) != EXPECTED_INPUT_SHAPE:

        raise ValueError(
            f"Unexpected model input: {video.shape}"
        )

    if not torch.isfinite(video).all():

        raise ValueError(
            "Non-finite input tensor values."
        )

    return video


class VideoPreprocessor:

    def __init__(self):

        if not FACE_MODEL_PATH.is_file():

            raise FileNotFoundError(
                f"Missing MediaPipe model: {FACE_MODEL_PATH}"
            )

        self.detector = create_detector()

        self.lock = threading.RLock()

        self.closed = False

    def preprocess(self, video_path):

        total_start = time.perf_counter()

        validation_start = time.perf_counter()

        metadata = validate_video(video_path)

        validation_ms = (
            time.perf_counter() - validation_start
        ) * 1000

        extraction_start = time.perf_counter()

        with self.lock:

            if self.closed:

                raise RuntimeError(
                    "Preprocessor is closed."
                )

            frames, detection_rate = process_video(
                video_path,
                self.detector
            )

        extraction_ms = (
            time.perf_counter() - extraction_start
        ) * 1000

        detection_rate = float(detection_rate)

        if not np.isfinite(detection_rate):

            raise ValueError(
                "Invalid landmark detection rate."
            )

        if not MIN_DETECTION_RATE <= detection_rate <= 1.0:

            raise ValueError(
                f"Insufficient mouth detection: "
                f"{detection_rate:.2%}"
            )

        normalization_start = time.perf_counter()

        tensor = normalize_roi(frames)

        normalization_ms = (
            time.perf_counter() - normalization_start
        ) * 1000

        return {

            "tensor": tensor,

            "frames": frames,

            "metadata": metadata,

            "detection_rate": detection_rate,

            "roi_shape": list(frames.shape),

            "input_shape": list(tensor.shape),

            "timing_ms": {

                "validation": validation_ms,

                "mouth_extraction": extraction_ms,

                "normalization": normalization_ms,

                "preprocessing_total": (
                    time.perf_counter() - total_start
                ) * 1000
            }
        }

    def close(self):

        with self.lock:

            if not self.closed:

                self.detector.close()

                self.closed = True

    def __enter__(self):

        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.close()
