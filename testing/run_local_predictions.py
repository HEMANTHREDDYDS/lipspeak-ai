
from pathlib import Path
import json
import time
import random

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from jiwer import wer, cer

from production.predictor import LipSpeakPredictor


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports/application_testing"

MANIFEST_PATH = REPORT_DIR / "test_manifest.csv"

PREDICTIONS_PATH = REPORT_DIR / "local_predictions.csv"

SUMMARY_PATH = REPORT_DIR / "local_prediction_summary.json"

CLOUD_TEMPLATE_PATH = REPORT_DIR / "cloud_predictions.csv"

SEED = 42


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)


def normalize(text):
    return " ".join(str(text).lower().strip().split())


def calculate_group_metrics(df):
    successful = df[df["status"] == "success"].copy()

    if successful.empty:
        return {
            "total_samples": len(df),
            "successful_predictions": 0,
            "failed_predictions": len(df),
            "wer": None,
            "cer": None,
            "sentence_accuracy": None,
        }

    references = successful["actual_transcript"].tolist()
    predictions = successful["local_prediction"].tolist()

    latency = successful["local_latency_ms"].to_numpy()

    return {
        "total_samples": int(len(df)),
        "successful_predictions": int(len(successful)),
        "failed_predictions": int(len(df) - len(successful)),
        "success_rate": float(len(successful) / len(df)),
        "wer": float(wer(references, predictions)),
        "cer": float(cer(references, predictions)),
        "sentence_accuracy": float(
            successful["sentence_correct"].mean()
        ),
        "grammar_valid_rate": float(
            successful["grammar_valid"].mean()
        ),
        "mean_latency_ms": float(np.mean(latency)),
        "median_latency_ms": float(np.median(latency)),
        "p95_latency_ms": float(np.percentile(latency, 95)),
        "min_latency_ms": float(np.min(latency)),
        "max_latency_ms": float(np.max(latency)),
    }


def main():
    set_seed()

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    manifest = pd.read_csv(MANIFEST_PATH)

    valid = manifest[
        manifest["category"].isin(["validation", "unseen"])
    ].copy()

    assert len(valid) == 20
    assert valid["filename"].is_unique
    assert set(valid["speaker_id"]) == {"s5", "s24"}

    records = []

    print("\n" + "=" * 65)
    print("LIPSPEAK AI - LOCAL APPLICATION TESTING")
    print("=" * 65)

    print("Device: CPU")
    print("Total videos:", len(valid))
    print("Loading frozen V3 model...")

    with LipSpeakPredictor(device="cpu") as predictor:

        print("Model loaded successfully.")

        # Warmup excluded from measured results.
        warmup_video = ROOT / valid.iloc[0]["video_path"]

        print("Running warmup prediction...")
        predictor.predict(str(warmup_video))

        for _, row in tqdm(
            valid.iterrows(),
            total=len(valid),
            desc="Local predictions",
        ):
            video_path = ROOT / row["video_path"]

            record = {
                "category": row["category"],
                "speaker_id": row["speaker_id"],
                "filename": row["filename"],
                "video_path": row["video_path"],
                "actual_transcript": normalize(
                    row["actual_transcript"]
                ),
                "local_prediction": "",
                "status": "failed",
                "sentence_correct": False,
                "grammar_valid": False,
                "local_latency_ms": None,
                "preprocessing_ms": None,
                "inference_ms": None,
                "detection_rate": None,
                "model_version": None,
                "checkpoint_epoch": None,
                "checkpoint_sha256": None,
                "error": "",
            }

            try:
                start = time.perf_counter()

                result = predictor.predict(str(video_path))

                elapsed_ms = (
                    time.perf_counter() - start
                ) * 1000

                prediction = normalize(result["transcript"])

                record.update({
                    "local_prediction": prediction,
                    "status": "success",
                    "sentence_correct": (
                        prediction == record["actual_transcript"]
                    ),
                    "grammar_valid": result["grammar_valid"],
                    "local_latency_ms": elapsed_ms,
                    "preprocessing_ms": result[
                        "timing_ms"
                    ].get("preprocessing_total"),
                    "inference_ms": result[
                        "timing_ms"
                    ].get("inference_total"),
                    "detection_rate": result[
                        "preprocessing"
                    ]["detection_rate"],
                    "model_version": result[
                        "model"
                    ]["model_version"],
                    "checkpoint_epoch": result[
                        "model"
                    ]["checkpoint_epoch"],
                    "checkpoint_sha256": result[
                        "model"
                    ]["checkpoint_sha256"],
                })

            except Exception as exc:
                record["error"] = str(exc)

            records.append(record)

    results = pd.DataFrame(records)

    results.to_csv(PREDICTIONS_PATH, index=False)

    summary = {
        "project": "LipSpeak AI",
        "phase": "17.2",
        "device": "cpu",
        "total_samples": int(len(results)),
        "validation": calculate_group_metrics(
            results[results["category"] == "validation"]
        ),
        "unseen": calculate_group_metrics(
            results[results["category"] == "unseen"]
        ),
        "overall": calculate_group_metrics(results),
        "model_retrained": False,
        "held_out_test_loaded": False,
        "personal_recordings": "deferred",
        "local_testing_passed": bool(
            (results["status"] == "success").all()
        ),
        "cloud_testing_completed": False,
    }

    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=4, allow_nan=False)

    # Prepare cloud results template.
    cloud = results[
        [
            "category",
            "speaker_id",
            "filename",
            "actual_transcript",
            "local_prediction",
        ]
    ].copy()

    cloud["cloud_prediction"] = ""
    cloud["cloud_status"] = ""
    cloud["cloud_latency_ms"] = np.nan
    cloud["cloud_error"] = ""

    # Avoid overwriting manually entered cloud results.
    if not CLOUD_TEMPLATE_PATH.exists():
        cloud.to_csv(CLOUD_TEMPLATE_PATH, index=False)
    else:
        print("\nExisting cloud results preserved.")

    print("\nLOCAL PREDICTIONS")
    print(
        results[
            [
                "filename",
                "actual_transcript",
                "local_prediction",
                "sentence_correct",
                "status",
            ]
        ].to_string(index=False)
    )

    print("\nSUMMARY")
    print(json.dumps(summary, indent=4))

    print("\nFILES GENERATED")
    print(PREDICTIONS_PATH)
    print(SUMMARY_PATH)
    print(CLOUD_TEMPLATE_PATH)

    print("\nPHASE 17.2 LOCAL TESTING COMPLETED")


if __name__ == "__main__":
    main()
