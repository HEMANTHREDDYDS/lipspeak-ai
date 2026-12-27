
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(
    "reports/production/benchmarks"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=100
    )

    args = parser.parse_args()

    output_dir = (
        ROOT / f"device_comparison_n{args.limit}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summaries = {}
    predictions = {}

    for device in ["mps", "cpu"]:

        directory = (
            ROOT / f"{device}_n{args.limit}"
        )

        summaries[device] = json.loads(

            (
                directory / "benchmark_summary.json"
            ).read_text()
        )

        predictions[device] = pd.read_csv(

            directory / "predictions.csv"
        )

    records = []

    for device, summary in summaries.items():

        latency = summary["timing_ms"]["end_to_end"]

        records.append({

            "device": device,

            "samples":
                summary["successful_samples"],

            "success_rate":
                summary["success_rate"],

            "wer":
                summary["production_metrics"]["wer"],

            "cer":
                summary["production_metrics"]["cer"],

            "sentence_accuracy":
                summary["production_metrics"][
                    "sentence_accuracy"
                ],

            "mean_latency_ms": latency["mean"],

            "p50_latency_ms": latency["p50"],

            "p95_latency_ms": latency["p95"],

            "p99_latency_ms": latency["p99"],

            "throughput":
                summary["successful_videos_per_second"],

            "mean_forward_ms":
                summary["timing_ms"][
                    "model_forward"
                ]["mean"],

            "mean_preprocessing_ms":
                summary["timing_ms"][
                    "preprocessing_total"
                ]["mean"],

            "frozen_prediction_agreement":
                summary["frozen_prediction_agreement"]
        })

    comparison = pd.DataFrame(records)

    comparison.to_csv(
        output_dir / "device_comparison.csv",
        index=False
    )

    paired = predictions["mps"].merge(

        predictions["cpu"],

        on=["speaker_id", "video_id"],

        suffixes=("_mps", "_cpu"),

        how="inner",

        validate="one_to_one"
    )

    if paired.empty:

        raise RuntimeError(
            "No shared successful predictions."
        )

    if not (
        paired["actual_mps"] ==
        paired["actual_cpu"]
    ).all():

        raise RuntimeError(
            "Reference transcript mismatch."
        )

    paired["prediction_agreement"] = (

        paired["predicted_mps"] ==
        paired["predicted_cpu"]
    )

    paired.to_csv(
        output_dir / "paired_predictions.csv",
        index=False
    )

    disagreements = paired[
        ~paired["prediction_agreement"]
    ]

    disagreements.to_csv(
        output_dir / "disagreements.csv",
        index=False
    )

    mps_mean = paired["end_to_end_mps"].mean()

    cpu_mean = paired["end_to_end_cpu"].mean()

    summary = {

        "requested_samples": args.limit,

        "paired_successful_samples": len(paired),

        "matching_predictions": int(
            paired["prediction_agreement"].sum()
        ),

        "different_predictions": len(disagreements),

        "prediction_agreement": float(
            paired["prediction_agreement"].mean()
        ),

        "paired_mps_mean_latency_ms":
            float(mps_mean),

        "paired_cpu_mean_latency_ms":
            float(cpu_mean),

        "mps_speedup_over_cpu":
            float(cpu_mean / mps_mean),

        "faster_device":
            "mps" if mps_mean < cpu_mean else "cpu",

        "device_comparison":
            comparison.to_dict(orient="records"),

        "model_weights_updated": False,

        "test_dataset_loaded": False,

        "comparison_completed": True
    }

    (
        output_dir / "comparison_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False
        )
    )

    # Device latency comparison.

    fig, ax = plt.subplots(figsize=(10, 6))

    comparison.set_index("device")[
        [
            "mean_latency_ms",
            "p50_latency_ms",
            "p95_latency_ms",
            "p99_latency_ms"
        ]
    ].T.plot.bar(ax=ax)

    ax.set_title(
        "CPU vs Apple MPS — Production Latency"
    )

    ax.set_ylabel("Milliseconds")

    ax.tick_params(
        axis="x",
        rotation=15
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "device_latency.png",
        dpi=200
    )

    plt.close(fig)

    # Model forward latency.

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        comparison["device"],
        comparison["mean_forward_ms"]
    )

    ax.set_title(
        "Neural Network Forward Pass"
    )

    ax.set_ylabel("Mean latency (ms)")

    fig.tight_layout()

    fig.savefig(
        output_dir / "model_forward_comparison.png",
        dpi=200
    )

    plt.close(fig)

    print("\nDEVICE COMPARISON\n")

    print(json.dumps(
        summary,
        indent=4
    ))


if __name__ == "__main__":

    main()
