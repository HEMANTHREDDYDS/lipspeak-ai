
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lipspeak.dataset_v2 import LipSpeakDatasetV2

from production.preprocessing import (
    normalize_roi,
    VideoPreprocessor
)


METADATA_PATH = Path(
    "data/processed/v3/splits/validation_encoded.csv"
)

REPORT_PATH = Path(
    "reports/production/preprocessing_parity.json"
)

SAMPLE_COUNT = 10
SEED = 42


def main():

    metadata = pd.read_csv(METADATA_PATH)

    dataset = LipSpeakDatasetV2(

        metadata_path=str(METADATA_PATH),

        augmentation="none"
    )

    rng = np.random.default_rng(SEED)

    indices = rng.choice(

        len(dataset),

        size=SAMPLE_COUNT,

        replace=False
    )

    records = []

    with VideoPreprocessor() as preprocessor:

        for index in indices:

            index = int(index)

            row = metadata.iloc[index]

            original = dataset[index]["video"]

            original = original.unsqueeze(0)

            with np.load(

                row["roi_path"],

                allow_pickle=False

            ) as data:

                cached_frames = data["frames"].copy()

            normalized = normalize_roi(cached_frames)

            normalization_difference = float(

                (original - normalized)

                .abs()

                .max()

                .item()
            )

            if not torch.equal(original, normalized):

                raise AssertionError(
                    "Normalization parity failed."
                )

            processed = preprocessor.preprocess(
                row["video_path"]
            )

            raw_frames = processed["frames"]

            pixel_difference = np.abs(

                raw_frames.astype(np.int16)

                - cached_frames.astype(np.int16)
            )

            raw_tensor_difference = float(

                (processed["tensor"] - original)

                .abs()

                .max()

                .item()
            )

            record = {

                "speaker_id": str(row["speaker_id"]),

                "video_id": str(row["video_id"]),

                "normalization_max_difference":
                    normalization_difference,

                "normalization_exact_match": True,

                "raw_roi_exact_match": bool(

                    np.array_equal(
                        raw_frames,
                        cached_frames
                    )
                ),

                "raw_roi_mean_pixel_difference": float(

                    pixel_difference.mean()
                ),

                "raw_roi_max_pixel_difference": int(

                    pixel_difference.max()
                ),

                "raw_tensor_max_difference":
                    raw_tensor_difference,

                "detection_rate": processed[
                    "detection_rate"
                ]
            }

            records.append(record)

            print(

                row["video_id"],

                "| normalization difference:",

                normalization_difference,

                "| raw ROI exact match:",

                record["raw_roi_exact_match"]
            )

    normalization_passed = all(

        item["normalization_exact_match"]

        for item in records
    )

    raw_parity_passed = all(

        item["raw_roi_exact_match"]

        for item in records
    )

    summary = {

        "dataset": "validation",

        "samples": len(records),

        "normalization_parity_passed":
            normalization_passed,

        "raw_roi_parity_passed":
            raw_parity_passed,

        "maximum_normalization_difference": max(

            item["normalization_max_difference"]

            for item in records
        ),

        "maximum_raw_pixel_difference": max(

            item["raw_roi_max_pixel_difference"]

            for item in records
        ),

        "model_weights_updated": False,

        "test_dataset_loaded": False,

        "records": records
    }

    REPORT_PATH.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    with open(REPORT_PATH, "w") as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nPREPROCESSING PARITY SUMMARY\n")

    print(json.dumps(summary, indent=4))

    if not normalization_passed:

        raise AssertionError(
            "Normalization parity failed."
        )

    if not raw_parity_passed:

        raise AssertionError(
            "Raw ROI parity differs. "
            "Review the saved report before deployment."
        )

    print("\nALL PREPROCESSING PARITY TESTS PASSED")


if __name__ == "__main__":

    main()
