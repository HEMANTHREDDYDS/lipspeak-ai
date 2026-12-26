
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset

import lipspeak.compare_hybrid_v3 as benchmark

from lipspeak.dataset_v3 import LipSpeakDatasetV3
from lipspeak.dataloader_v3 import multitask_collate_fn


OUTPUT_DIR = Path(
    "reports/v3/hybrid_optimization"
)

CANDIDATE_COUNTS = [8, 16, 32, 64, 128]

BEAM_WIDTHS = [5, 10, 20]

FUSION_COEFFICIENTS = [
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
    5.0
]


def rank_results(results):

    return (
        pd.DataFrame(results)
        .sort_values(
            [
                "wer",
                "cer",
                "sentence_accuracy",
                "processing_ms_per_video"
            ],
            ascending=[
                True,
                True,
                False,
                True
            ]
        )
        .reset_index(drop=True)
    )


def run_experiment(
    loader,
    device,
    beam_width,
    candidate_count,
    sample_count
):

    experiment_dir = (
        OUTPUT_DIR
        / f"n{sample_count}"
        / f"beam{beam_width}_candidates{candidate_count}"
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 65)

    print(
        f"Beam width: {beam_width} | "
        f"Candidates: {candidate_count}"
    )

    results, timing = (
        benchmark.evaluate_checkpoint(
            name="position",
            loader=loader,
            device=device,
            beam_width=beam_width,
            candidate_count=candidate_count,
            output_dir=experiment_dir
        )
    )

    processing_ms = (
        timing["forward_ms_per_video"]
        + timing["candidate_scoring_ms_per_video"]
    )

    records = []

    for result in results:

        if not result["decoder"].startswith(
            "hybrid_beta_"
        ):
            continue

        records.append({

            **result,

            "beam_width": beam_width,

            "candidate_count": candidate_count,

            "forward_ms_per_video":
                timing["forward_ms_per_video"],

            "candidate_scoring_ms_per_video":
                timing[
                    "candidate_scoring_ms_per_video"
                ],

            "processing_ms_per_video":
                processing_ms
        })

    with open(
        experiment_dir / "timing.json",
        "w"
    ) as file:

        json.dump(
            timing,
            file,
            indent=4
        )

    return records


def generate_plots(
    candidate_results,
    beam_results,
    ranking,
    output_dir
):

    candidate_best = (
        rank_results(candidate_results)
        .drop_duplicates("candidate_count")
        .sort_values("candidate_count")
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        candidate_best["candidate_count"],
        candidate_best["wer"] * 100,
        marker="o"
    )

    plt.xlabel("Candidate count")
    plt.ylabel("Best WER (%)")
    plt.title("Candidate Count Optimization")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "candidate_wer.png",
        dpi=160
    )

    plt.close()

    plt.figure(figsize=(10, 6))

    plt.plot(
        candidate_best["candidate_count"],
        candidate_best[
            "processing_ms_per_video"
        ],
        marker="o"
    )

    plt.xlabel("Candidate count")
    plt.ylabel("Processing time (ms/video)")
    plt.title("Candidate Count vs Processing Time")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "candidate_latency.png",
        dpi=160
    )

    plt.close()

    beam_best = (
        rank_results(beam_results)
        .drop_duplicates("beam_width")
        .sort_values("beam_width")
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        beam_best["beam_width"],
        beam_best["wer"] * 100,
        marker="o"
    )

    plt.xlabel("Beam width")
    plt.ylabel("Best WER (%)")
    plt.title("Beam Width Optimization")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "beam_wer.png",
        dpi=160
    )

    plt.close()

    best = ranking.iloc[0]

    fusion = ranking[
        (
            ranking["candidate_count"]
            == best["candidate_count"]
        )
        &
        (
            ranking["beam_width"]
            == best["beam_width"]
        )
    ].sort_values("beta")

    plt.figure(figsize=(10, 6))

    plt.plot(
        fusion["beta"],
        fusion["wer"] * 100,
        marker="o"
    )

    plt.xlabel("Fusion coefficient")
    plt.ylabel("WER (%)")
    plt.title("Fine-Grained Fusion Optimization")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "fusion_wer.png",
        dpi=160
    )

    plt.close()

    plt.figure(figsize=(10, 6))

    plt.scatter(
        ranking["processing_ms_per_video"],
        ranking["wer"] * 100,
        alpha=0.7
    )

    plt.xlabel("Processing time (ms/video)")
    plt.ylabel("WER (%)")
    plt.title("Accuracy vs Inference Efficiency")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "accuracy_latency_tradeoff.png",
        dpi=160
    )

    plt.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=1000
    )

    args = parser.parse_args()

    if args.limit <= 0:
        raise ValueError(
            "Sample limit must be positive."
        )

    torch.set_num_threads(2)

    device = benchmark.select_device()

    benchmark.BETAS = FUSION_COEFFICIENTS

    dataset = LipSpeakDatasetV3(
        metadata_path=(
            "data/processed/v3/splits/"
            "validation_encoded.csv"
        ),
        augmentation="none"
    )

    generator = torch.Generator()
    generator.manual_seed(42)

    sample_count = min(
        args.limit,
        len(dataset)
    )

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:sample_count].tolist()

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=16,
        shuffle=False,
        num_workers=0,
        collate_fn=multitask_collate_fn
    )

    output_dir = (
        OUTPUT_DIR / f"n{sample_count}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLIPSPEAK V3 DECODER OPTIMIZATION")

    print("Device:", device)

    print("Validation samples:", sample_count)

    print("Checkpoint: Epoch 7")

    print("Test dataset: NOT LOADED")

    print("\nSTAGE 1: CANDIDATE OPTIMIZATION")

    candidate_results = []

    for candidate_count in CANDIDATE_COUNTS:

        candidate_results.extend(
            run_experiment(
                loader=loader,
                device=device,
                beam_width=10,
                candidate_count=candidate_count,
                sample_count=sample_count
            )
        )

    candidate_ranking = rank_results(
        candidate_results
    )

    candidate_ranking.to_csv(
        output_dir / "candidate_ranking.csv",
        index=False
    )

    best_candidate_count = int(
        candidate_ranking.iloc[0][
            "candidate_count"
        ]
    )

    print(
        "\nBest candidate count:",
        best_candidate_count
    )

    print("\nSTAGE 2: BEAM WIDTH OPTIMIZATION")

    beam_results = [

        result

        for result in candidate_results

        if result["candidate_count"]
        == best_candidate_count
    ]

    new_results = []

    for beam_width in BEAM_WIDTHS:

        if beam_width == 10:
            continue

        results = run_experiment(
            loader=loader,
            device=device,
            beam_width=beam_width,
            candidate_count=best_candidate_count,
            sample_count=sample_count
        )

        beam_results.extend(results)

        new_results.extend(results)

    rank_results(beam_results).to_csv(
        output_dir / "beam_ranking.csv",
        index=False
    )

    ranking = rank_results(
        candidate_results + new_results
    )

    ranking.insert(
        0,
        "rank",
        range(1, len(ranking) + 1)
    )

    ranking.to_csv(
        output_dir / "optimization_ranking.csv",
        index=False
    )

    records = json.loads(
        ranking.to_json(
            orient="records"
        )
    )

    best = records[0]

    baseline_wer = 0.12533333333333333

    summary = {

        "model": "LipSpeakNetV3",

        "dataset": "validation",

        "samples": sample_count,

        "device": str(device),

        "checkpoint_epoch": 7,

        "candidate_counts":
            CANDIDATE_COUNTS,

        "beam_widths":
            BEAM_WIDTHS,

        "fusion_coefficients":
            FUSION_COEFFICIENTS,

        "configurations_evaluated":
            len(ranking),

        "selection_metric": "wer",

        "best_configuration": best,

        "previous_full_validation_wer":
            baseline_wer,

        "relative_wer_improvement_percent": (

            (
                baseline_wer - best["wer"]
            )
            / baseline_wer * 100

            if sample_count == 1000

            else None
        ),

        "top_10_configurations":
            records[:10],

        "test_dataset_loaded": False
    }

    with open(
        output_dir / "optimization_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    generate_plots(
        candidate_results,
        beam_results,
        ranking,
        output_dir
    )

    print("\nTOP 10 CONFIGURATIONS\n")

    print(
        ranking[
            [
                "rank",
                "beam_width",
                "candidate_count",
                "beta",
                "wer",
                "cer",
                "sentence_accuracy",
                "processing_ms_per_video"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nBEST CONFIGURATION\n")

    print(
        json.dumps(
            best,
            indent=4
        )
    )

    print("\nReports saved to:", output_dir)


if __name__ == "__main__":

    main()
