
import argparse
import json
import os
import sys
import time
import uuid

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from production.config import (
    PROJECT_ROOT,
    OUTPUT_DIR
)

from production.preprocessing import VideoPreprocessor

from production.inference_engine import (
    LipSpeakInferenceEngine
)


class LipSpeakPredictor:

    def __init__(self, device="auto"):

        start = time.perf_counter()

        # Original preprocessing uses a relative
        # MediaPipe model path.
        if Path.cwd().resolve() != PROJECT_ROOT:

            raise RuntimeError(
                "Run LipSpeak from the project root."
            )

        self.engine = LipSpeakInferenceEngine(
            device=device
        )

        self.preprocessor = VideoPreprocessor()

        self.initialization_ms = (
            time.perf_counter() - start
        ) * 1000

    def predict(self, video_path):

        start = time.perf_counter()

        preprocessing = self.preprocessor.preprocess(
            video_path
        )

        inference = self.engine.predict(
            preprocessing["tensor"]
        )

        warnings = list(
            preprocessing["metadata"]["warnings"]
        )

        warnings.append(
            "Predictions are restricted to GRID's "
            "51-word vocabulary and six-word grammar."
        )

        if preprocessing["detection_rate"] < 0.95:

            warnings.append(
                "Some frames required landmark interpolation."
            )

        return {

            "prediction_id": str(uuid.uuid4()),

            "status": "success",

            "created_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),

            "transcript": inference["transcript"],

            "word_count": inference["word_count"],

            "grammar_valid": inference["grammar_valid"],

            "video": preprocessing["metadata"],

            "preprocessing": {

                "detection_rate": preprocessing[
                    "detection_rate"
                ],

                "roi_shape": preprocessing["roi_shape"],

                "input_shape": preprocessing["input_shape"]
            },

            "alternative_predictions": inference[
                "alternative_predictions"
            ],

            "word_predictions": inference[
                "word_predictions"
            ],

            "mean_selected_word_head_probability":
                inference[
                    "mean_selected_word_head_probability"
                ],

            "confidence_calibrated": False,

            "model": inference["model"],

            "timing_ms": {

                "initialization": self.initialization_ms,

                **preprocessing["timing_ms"],

                **inference["timing_ms"],

                "end_to_end": (
                    time.perf_counter() - start
                ) * 1000
            },

            "warnings": warnings
        }

    def close(self):

        self.preprocessor.close()

    def __enter__(self):

        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.close()


def save_prediction(result, output_dir):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_id = result["prediction_id"]

    destination = (
        output_dir / f"{prediction_id}.json"
    )

    temporary_path = destination.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(

            result,

            file,

            indent=4,

            allow_nan=False
        )

    os.replace(
        temporary_path,
        destination
    )

    return destination


def main():

    parser = argparse.ArgumentParser(

        description="LipSpeak AI raw video inference"
    )

    parser.add_argument(

        "--video",

        required=True,

        help="Path to a video file"
    )

    parser.add_argument(

        "--device",

        choices=["auto", "mps", "cpu", "cuda"],

        default="auto"
    )

    parser.add_argument(

        "--output-dir",

        default=str(OUTPUT_DIR)
    )

    parser.add_argument(

        "--no-save",

        action="store_true"
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    np.random.seed(42)

    torch.set_num_threads(2)

    try:

        with LipSpeakPredictor(

            device=args.device

        ) as predictor:

            result = predictor.predict(args.video)

        print("\n" + "=" * 55)

        print("LIPSPEAK AI — VIDEO TO TEXT")

        print("=" * 55)

        print("\nPredicted transcript:")

        print(result["transcript"])

        print("\nFull prediction response:\n")

        print(

            json.dumps(

                result,

                indent=4,

                allow_nan=False
            )
        )

        if not args.no_save:

            destination = save_prediction(

                result,

                args.output_dir
            )

            print("\nPrediction saved to:")

            print(destination)

        return 0

    except Exception as error:

        print(

            json.dumps({

                "status": "error",

                "error_type": type(error).__name__,

                "message": str(error)

            }, indent=4),

            file=sys.stderr
        )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
