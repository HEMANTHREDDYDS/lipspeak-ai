
import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm

from lipspeak.decoder import calculate_metrics

from production.predictor import LipSpeakPredictor


METADATA_PATH = Path(
    "data/processed/v3/splits/validation_encoded.csv"
)

FROZEN_PREDICTIONS_PATH = Path(
    "reports/final/validation/validation_predictions.csv"
)

OUTPUT_DIR = Path(
    "reports/production/benchmarks"
)

SEED = 42

TIMING_FIELDS = [
    "validation",
    "mouth_extraction",
    "normalization",
    "preprocessing_total",
    "tensor_transfer",
    "model_forward",
    "decoding",
    "inference_total",
    "end_to_end"
]


def normalize(text):

    return " ".join(str(text).lower().split())


def latency_statistics(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99))
    }


def save_json(data, path):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )


def load_samples(limit):

    metadata = pd.read_csv(METADATA_PATH)

    frozen = pd.read_csv(
        FROZEN_PREDICTIONS_PATH
    )

    if set(metadata["speaker_id"]) != {"s5"}:

        raise RuntimeError(
            "Benchmark must use validation speaker s5."
        )

    if set(frozen["speaker_id"]) != {"s5"}:

        raise RuntimeError(
            "Invalid frozen validation predictions."
        )

    prediction_column = "hybrid_beta_3"

    frozen = frozen[
        [
            "speaker_id",
            "video_id",
            "actual",
            prediction_column
        ]
    ].rename(columns={
        "actual": "frozen_actual",
        prediction_column: "frozen_prediction"
    })

    metadata = metadata.merge(
        frozen,
        on=["speaker_id", "video_id"],
        how="left",
        validate="one_to_one"
    )

    if metadata["frozen_prediction"].isna().any():

        raise RuntimeError(
            "Missing frozen predictions."
        )

    if not all(
        normalize(a) == normalize(b)
        for a, b in zip(
            metadata["transcript"],
            metadata["frozen_actual"]
        )
    ):

        raise RuntimeError(
            "Reference transcript mismatch."
        )

    return metadata.sample(
        n=min(limit, len(metadata)),
        random_state=SEED
    ).reset_index(drop=True)


def create_plots(results, output_dir):

    figures_dir = output_dir / "figures"

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # End-to-end latency distribution.

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        results["end_to_end"],
        bins=20,
        edgecolor="black",
        alpha=0.8
    )

    ax.axvline(
        results["end_to_end"].median(),
        linestyle="--",
        label="Median"
    )

    ax.set_title(
        "Production End-to-End Latency"
    )

    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Number of videos")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        figures_dir / "latency_distribution.png",
        dpi=200
    )

    plt.close(fig)

    # Processing time breakdown.

    components = [
        "validation",
        "mouth_extraction",
        "normalization",
        "tensor_transfer",
        "model_forward",
        "decoding"
    ]

    averages = results[components].mean()

    fig, ax = plt.subplots(figsize=(10, 5))

    averages.sort_values().plot.barh(ax=ax)

    ax.set_title(
        "Mean Processing Time by Component"
    )

    ax.set_xlabel("Milliseconds")

    fig.tight_layout()

    fig.savefig(
        figures_dir / "processing_breakdown.png",
        dpi=200
    )

    plt.close(fig)

    # Latency across sequential requests.

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        np.arange(1, len(results) + 1),
        results["end_to_end"],
        linewidth=1.5
    )

    ax.axhline(
        results["end_to_end"].median(),
        linestyle="--",
        label="Median"
    )

    ax.set_title(
        "Latency Across Sequential Requests"
    )

    ax.set_xlabel("Successful request")
    ax.set_ylabel("Latency (ms)")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        figures_dir / "request_latency.png",
        dpi=200
    )

    plt.close(fig)


def benchmark(samples, device, warmup):

    output_dir = (
        OUTPUT_DIR /
        f"{device}_n{len(samples)}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []
    failures = []

    with LipSpeakPredictor(
        device=device
    ) as predictor:

        print("\nDevice:", predictor.engine.device)

        print("Warmup requests:", warmup)

        # Warmup is excluded from benchmark timing.

        for index in range(warmup):

            row = samples.iloc[
                index % len(samples)
            ]

            predictor.predict(
                row["video_path"]
            )

        wall_start = time.perf_counter()

        for row in tqdm(
            samples.itertuples(index=False),
            total=len(samples),
            desc=f"Benchmarking {device}"
        ):

            try:

                result = predictor.predict(
                    row.video_path
                )

                actual = normalize(
                    row.transcript
                )

                predicted = normalize(
                    result["transcript"]
                )

                frozen_prediction = normalize(
                    row.frozen_prediction
                )

                alternatives = result[
                    "alternative_predictions"
                ]

                all_predictions = [
                    predicted,
                    normalize(
                        alternatives["ctc_greedy"]
                    ),
                    normalize(
                        alternatives["grammar_beam"]
                    ),
                    normalize(
                        alternatives["position_only"]
                    )
                ]

                records.append({

                    "speaker_id": row.speaker_id,

                    "video_id": row.video_id,

                    "actual": actual,

                    "predicted": predicted,

                    "frozen_prediction":
                        frozen_prediction,

                    "sentence_correct":
                        actual == predicted,

                    "frozen_prediction_match":
                        predicted == frozen_prediction,

                    "all_decoders_agree":
                        len(set(all_predictions)) == 1,

                    "grammar_valid":
                        result["grammar_valid"],

                    "detection_rate":
                        result["preprocessing"][
                            "detection_rate"
                        ],

                    "mean_head_probability":
                        result[
                            "mean_selected_word_head_probability"
                        ],

                    **result["timing_ms"]
                })

            except Exception as error:

                failures.append({

                    "speaker_id": row.speaker_id,

                    "video_id": row.video_id,

                    "error_type":
                        type(error).__name__,

                    "error": str(error)
                })

        wall_seconds = (
            time.perf_counter() - wall_start
        )

        model_information = (
            predictor.engine.model_information
        )

        initialization_ms = (
            predictor.initialization_ms
        )

    results = pd.DataFrame(records)

    results.to_csv(
        output_dir / "predictions.csv",
        index=False
    )

    pd.DataFrame(
        failures,
        columns=[
            "speaker_id",
            "video_id",
            "error_type",
            "error"
        ]
    ).to_csv(
        output_dir / "failures.csv",
        index=False
    )

    if results.empty:

        raise RuntimeError(
            "All benchmark requests failed."
        )

    metrics = calculate_metrics(
        results["actual"].tolist(),
        results["predicted"].tolist()
    )

    frozen_metrics = calculate_metrics(
        results["actual"].tolist(),
        results["frozen_prediction"].tolist()
    )

    timing = {

        field: latency_statistics(
            results[field]
        )

        for field in TIMING_FIELDS
    }

    summary = {

        "model": model_information,

        "dataset": "validation",

        "speaker": "s5",

        "device": str(
            model_information["device"]
        ),

        "requested_samples": len(samples),

        "successful_samples": len(results),

        "failed_samples": len(failures),

        "warmup_requests": warmup,

        "success_rate":
            len(results) / len(samples),

        "initialization_ms":
            initialization_ms,

        "production_metrics": {

            key: float(value)

            for key, value in metrics.items()
        },

        "frozen_subset_metrics": {

            key: float(value)

            for key, value in frozen_metrics.items()
        },

        "frozen_prediction_agreement": float(
            results["frozen_prediction_match"].mean()
        ),

        "all_decoder_agreement": float(
            results["all_decoders_agree"].mean()
        ),

        "grammar_valid_rate": float(
            results["grammar_valid"].mean()
        ),

        "mean_detection_rate": float(
            results["detection_rate"].mean()
        ),

        "timing_ms": timing,

        "wall_seconds": wall_seconds,

        "successful_videos_per_second":
            len(results) / wall_seconds,

        "includes_raw_video_preprocessing": True,

        "includes_network_latency": False,

        "batch_size": 1,

        "concurrent_requests": 1,

        "model_weights_updated": False,

        "test_dataset_loaded": False,

        "benchmark_completed": True
    }

    save_json(
        summary,
        output_dir / "benchmark_summary.json"
    )

    create_plots(
        results,
        output_dir
    )

    print("\nBENCHMARK COMPLETED\n")

    print(json.dumps(
        summary,
        indent=4
    ))

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["mps", "cpu", "cuda"],
        default="mps"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=100
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if args.limit <= 0:

        parser.error("--limit must be positive")

    if args.warmup < 0:

        parser.error("--warmup cannot be negative")

    torch.manual_seed(SEED)

    np.random.seed(SEED)

    torch.set_num_threads(2)

    samples = load_samples(args.limit)

    benchmark(
        samples,
        args.device,
        args.warmup
    )


if __name__ == "__main__":

    main()
