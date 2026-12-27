
import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from production.predictor import LipSpeakPredictor


SAMPLE_VIDEO = Path(
    "data/inference/input/sample.mpg"
)

REPORT_PATH = Path(
    "reports/production/reliability_summary.json"
)


def create_synthetic_video(path, seconds):

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        25.0,
        (360, 288)
    )

    if not writer.isOpened():

        raise RuntimeError(
            "Unable to create synthetic video."
        )

    try:

        for _ in range(int(seconds * 25)):

            frame = np.zeros(
                (288, 360, 3),
                dtype=np.uint8
            )

            writer.write(frame)

    finally:

        writer.release()


def run_case(name, action, expected_error=None):

    start = time.perf_counter()

    try:

        action()

        passed = expected_error is None

        message = (
            "Successful execution"
            if passed
            else "Expected rejection did not occur"
        )

    except Exception as error:

        passed = (
            expected_error is not None
            and expected_error.lower()
            in str(error).lower()
        )

        message = (
            f"{type(error).__name__}: {error}"
        )

    result = {

        "test": name,

        "passed": passed,

        "message": message,

        "duration_ms": (
            time.perf_counter() - start
        ) * 1000
    }

    print(
        "PASS" if passed else "FAIL",
        "|",
        name,
        "|",
        message
    )

    return result


def main():

    torch.set_num_threads(2)

    if not SAMPLE_VIDEO.is_file():

        raise FileNotFoundError(SAMPLE_VIDEO)

    records = []

    with tempfile.TemporaryDirectory() as directory:

        root = Path(directory)

        empty = root / "empty.mp4"

        empty.touch()

        unsupported = root / "unsupported.txt"

        unsupported.write_text("Not a video")

        corrupted = root / "corrupted.mp4"

        corrupted.write_bytes(
            b"This is not a valid video"
        )

        no_face = root / "no_face.mp4"

        create_synthetic_video(
            no_face,
            seconds=3
        )

        long_video = root / "long_video.mp4"

        create_synthetic_video(
            long_video,
            seconds=6
        )

        with LipSpeakPredictor(
            device="auto"
        ) as predictor:

            def valid_prediction():

                result = predictor.predict(
                    SAMPLE_VIDEO
                )

                assert result["status"] == "success"

                assert result["grammar_valid"]

                assert result["word_count"] == 6

                assert result["model"][
                    "checkpoint_verified"
                ]

            records.append(
                run_case(
                    "Valid video",
                    valid_prediction
                )
            )

            invalid_cases = [

                (
                    "Missing video",
                    root / "missing.mp4",
                    "Video not found"
                ),

                (
                    "Empty video",
                    empty,
                    "Video file is empty"
                ),

                (
                    "Unsupported format",
                    unsupported,
                    "Unsupported video format"
                ),

                (
                    "Corrupted video",
                    corrupted,
                    "Unable to open video"
                ),

                (
                    "Video without face",
                    no_face,
                    "Low detection rate"
                ),

                (
                    "Excessive duration",
                    long_video,
                    "Video duration exceeds"
                )
            ]

            for name, path, expected in invalid_cases:

                records.append(

                    run_case(

                        name,

                        lambda p=path:
                            predictor.predict(p),

                        expected_error=expected
                    )
                )

            def repeated_prediction():

                transcripts = [

                    predictor.predict(
                        SAMPLE_VIDEO
                    )["transcript"]

                    for _ in range(5)
                ]

                assert len(set(transcripts)) == 1, (
                    "Inconsistent repeated predictions"
                )

            records.append(

                run_case(

                    "Repeated input consistency",

                    repeated_prediction
                )
            )

            def recovery_after_errors():

                result = predictor.predict(
                    SAMPLE_VIDEO
                )

                assert result["status"] == "success"

                assert result["grammar_valid"]

            records.append(

                run_case(

                    "Recovery after invalid inputs",

                    recovery_after_errors
                )
            )

    passed = sum(
        item["passed"]
        for item in records
    )

    summary = {

        "total_tests": len(records),

        "passed_tests": passed,

        "failed_tests": len(records) - passed,

        "pass_rate": passed / len(records),

        "all_tests_passed":
            passed == len(records),

        "model_weights_updated": False,

        "test_dataset_loaded": False,

        "records": records
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(

        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nRELIABILITY TEST SUMMARY\n")

    print(json.dumps(
        summary,
        indent=4
    ))

    if not summary["all_tests_passed"]:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
