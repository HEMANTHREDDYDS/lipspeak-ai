
import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from production.preprocessing import VideoPreprocessor
from production.inference_engine import LipSpeakInferenceEngine
from lipspeak.decoder import calculate_metrics


ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = (
    ROOT /
    "data/processed/v3/splits/validation_encoded.csv"
)

OUTPUT_DIR = (
    ROOT /
    "artifacts/databricks_upload/validation_samples"
)

REPORT_DIR = ROOT / "reports/mlops"

SAMPLE_COUNT = 10
SEED = 42


def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def main():

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    torch.set_num_threads(2)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata = pd.read_csv(METADATA_PATH)

    assert set(metadata["speaker_id"]) == {"s5"}

    samples = metadata.sample(
        n=SAMPLE_COUNT,
        random_state=SEED
    ).reset_index(drop=True)

    print("=" * 60)
    print("LIPSPEAK AI - VALIDATION SAMPLE EXPORT")
    print("=" * 60)

    print("Samples:", len(samples))
    print("Device: CPU")
    print("Dataset: Validation")

    engine = LipSpeakInferenceEngine(
        device="cpu"
    )

    tensors = []
    records = []

    with VideoPreprocessor() as preprocessor:

        for index, row in samples.iterrows():

            video_path = ROOT / row["video_path"]

            start = time.perf_counter()

            processed = preprocessor.preprocess(
                video_path
            )

            tensor = processed["tensor"]

            assert tensor.shape == (
                1, 1, 75, 64, 128
            )

            assert tensor.dtype == torch.float32

            assert torch.isfinite(tensor).all()

            result = engine.predict(tensor)

            prediction = result["transcript"]

            actual = " ".join(
                str(row["transcript"])
                .lower()
                .split()
            )

            tensors.append(
                tensor.cpu().numpy()[0]
            )

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            record = {

                "sample_index": int(index),

                "speaker_id": str(
                    row["speaker_id"]
                ),

                "video_id": str(
                    row["video_id"]
                ),

                "actual": actual,

                "local_prediction": prediction,

                "sentence_correct":
                    prediction == actual,

                "detection_rate": float(
                    processed["detection_rate"]
                ),

                "local_latency_ms": elapsed_ms
            }

            records.append(record)

            print(
                f"\n[{index + 1}/{SAMPLE_COUNT}] "
                f"{row['video_id']}"
            )

            print("Actual:   ", actual)
            print("Predicted:", prediction)

    tensor_array = np.stack(
        tensors,
        axis=0
    ).astype(np.float32)

    assert tensor_array.shape == (
        SAMPLE_COUNT, 1, 75, 64, 128
    )

    tensor_path = (
        OUTPUT_DIR / "validation_tensors.npz"
    )

    metadata_path = (
        OUTPUT_DIR / "validation_metadata.csv"
    )

    np.savez_compressed(
        tensor_path,
        tensors=tensor_array
    )

    results_df = pd.DataFrame(records)

    results_df.to_csv(
        metadata_path,
        index=False
    )

    metrics = calculate_metrics(

        results_df["actual"].tolist(),

        results_df["local_prediction"].tolist()
    )

    summary = {

        "dataset": "validation",

        "speaker": "s5",

        "samples": len(records),

        "device": "cpu",

        "tensor_shape": list(
            tensor_array.shape
        ),

        "tensor_dtype": str(
            tensor_array.dtype
        ),

        "tensor_min": float(
            tensor_array.min()
        ),

        "tensor_max": float(
            tensor_array.max()
        ),

        "local_metrics": metrics,

        "tensor_sha256":
            calculate_sha256(tensor_path),

        "metadata_sha256":
            calculate_sha256(metadata_path),

        "model_weights_updated": False,

        "test_dataset_loaded": False,

        "export_completed": True
    }

    summary_text = json.dumps(
        summary,
        indent=4,
        allow_nan=False
    )

    (
        OUTPUT_DIR / "validation_export_summary.json"
    ).write_text(summary_text)

    (
        REPORT_DIR / "validation_export_summary.json"
    ).write_text(summary_text)

    print("\n" + "=" * 60)
    print("EXPORT SUMMARY")
    print("=" * 60)

    print(summary_text)

    print("\nExport completed successfully")


if __name__ == "__main__":

    main()

