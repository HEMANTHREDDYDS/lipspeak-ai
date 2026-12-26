
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from tqdm import tqdm
from torch.utils.data import DataLoader, Subset

from lipspeak.model_v3 import LipSpeakNetV3
from lipspeak.dataset_v3 import LipSpeakDatasetV3
from lipspeak.dataloader_v3 import multitask_collate_fn

from lipspeak.decoder import (
    GreedyCTCDecoder,
    calculate_metrics
)

from lipspeak.grid_grammar import is_valid_sentence

from lipspeak.hybrid_decoder_v3 import (
    HybridCTCPositionDecoder
)


MODEL_DIR = Path(
    "experiments/v3_multitask/models"
)

CHECKPOINTS = {
    "ctc": "best_ctc_model.pt",
    "position": "best_position_model.pt",
    "joint": "best_joint_model.pt",
    "last": "last_model.pt"
}

BETAS = [
    0.0,
    0.1,
    0.25,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
    5.0
]


def select_device():

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def synchronize(device):

    if device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cuda":
        torch.cuda.synchronize()


def normalize(text):

    return " ".join(
        text.lower().split()
    )


@torch.inference_mode()
def evaluate_checkpoint(
    name,
    loader,
    device,
    beam_width,
    candidate_count,
    output_dir
):

    path = MODEL_DIR / CHECKPOINTS[name]

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    model = LipSpeakNetV3(
        **checkpoint["config"]["model"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    epoch = checkpoint["epoch"]

    greedy = GreedyCTCDecoder()

    hybrid = HybridCTCPositionDecoder(
        beam_width=beam_width,
        candidate_count=candidate_count
    )

    methods = [
        "greedy",
        "grammar_beam",
        "position"
    ] + [
        f"hybrid_beta_{beta:g}"
        for beta in BETAS
    ]

    predictions = {
        method: []
        for method in methods
    }

    references = []
    records = []

    forward_seconds = 0.0
    hybrid_seconds = 0.0

    print(
        f"\nCheckpoint: {name} | Epoch: {epoch}"
    )

    for batch in tqdm(
        loader,
        desc=f"Evaluating {name}"
    ):

        if set(batch["speaker_ids"]) != {"s5"}:

            raise RuntimeError(
                "Only validation speaker s5 is allowed."
            )

        videos = batch["videos"].to(device)

        synchronize(device)
        start = time.perf_counter()

        outputs = model(videos)

        synchronize(device)

        forward_seconds += (
            time.perf_counter() - start
        )

        ctc_logits = (
            outputs["ctc_logits"]
            .detach()
            .float()
            .cpu()
        )

        position_logits = [
            logits.detach().float().cpu()
            for logits in outputs[
                "position_logits"
            ]
        ]

        greedy_predictions = greedy.decode(
            ctc_logits
        )

        start = time.perf_counter()

        scored = hybrid.score_batch(
            ctc_logits,
            position_logits
        )

        hybrid_seconds += (
            time.perf_counter() - start
        )

        for index, sample in enumerate(scored):

            actual = normalize(
                batch["transcripts"][index]
            )

            references.append(actual)

            row = {
                "video_id":
                    batch["video_ids"][index],

                "speaker_id":
                    batch["speaker_ids"][index],

                "actual": actual,

                "greedy": normalize(
                    greedy_predictions[index]
                ),

                "grammar_beam": normalize(
                    sample["grammar_prediction"]
                ),

                "position": normalize(
                    sample["position_prediction"]
                )
            }

            for beta in BETAS:

                method = f"hybrid_beta_{beta:g}"

                row[method] = normalize(
                    hybrid.select_candidate(
                        sample,
                        beta=beta
                    )
                )

            for method in methods:

                predictions[method].append(
                    row[method]
                )

            records.append(row)

    count = len(references)

    results = []

    for method in methods:

        predicted = predictions[method]

        metrics = calculate_metrics(
            references,
            predicted
        )

        correct = sum(
            actual == prediction
            for actual, prediction in zip(
                references,
                predicted
            )
        )

        valid = sum(
            is_valid_sentence(sentence)
            for sentence in predicted
        )

        beta = (
            float(method.split("_")[-1])
            if method.startswith("hybrid_beta_")
            else None
        )

        results.append({
            "checkpoint": name,
            "checkpoint_path": str(path),
            "epoch": epoch,
            "decoder": method,
            "beta": beta,
            "samples": count,
            "wer": metrics["wer"],
            "cer": metrics["cer"],
            "sentence_accuracy":
                metrics["sentence_accuracy"],
            "correct_sentences": correct,
            "valid_sentence_rate": valid / count
        })

    pd.DataFrame(records).to_csv(
        output_dir / f"{name}_predictions.csv",
        index=False
    )

    ranking = pd.DataFrame(results).sort_values(
        ["wer", "cer", "sentence_accuracy"],
        ascending=[True, True, False]
    )

    ranking.to_csv(
        output_dir / f"{name}_ranking.csv",
        index=False
    )

    timing = {
        "checkpoint": name,
        "epoch": epoch,
        "samples": count,
        "forward_seconds": forward_seconds,
        "candidate_scoring_seconds": hybrid_seconds,
        "forward_ms_per_video":
            forward_seconds * 1000 / count,
        "candidate_scoring_ms_per_video":
            hybrid_seconds * 1000 / count
    }

    print(
        ranking[
            [
                "decoder",
                "wer",
                "cer",
                "sentence_accuracy"
            ]
        ].to_string(index=False)
    )

    del model

    if device.type == "mps":
        torch.mps.empty_cache()

    return results, timing


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=100
    )

    parser.add_argument(
        "--beam-width",
        type=int,
        default=10
    )

    parser.add_argument(
        "--candidates",
        type=int,
        default=32
    )

    parser.add_argument(
        "--checkpoint",
        choices=[
            "ctc",
            "position",
            "joint",
            "last",
            "all"
        ],
        default="all"
    )

    args = parser.parse_args()

    if min(
        args.limit,
        args.beam_width,
        args.candidates
    ) <= 0:

        raise ValueError(
            "Arguments must be positive."
        )

    device = select_device()

    # Restrict CPU threading for small
    # repeated CTC scoring operations.
    torch.set_num_threads(2)

    dataset = LipSpeakDatasetV3(
        metadata_path=(
            "data/processed/v3/splits/"
            "validation_encoded.csv"
        ),
        augmentation="none"
    )

    generator = torch.Generator()
    generator.manual_seed(42)

    count = min(
        args.limit,
        len(dataset)
    )

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:count].tolist()

    subset = Subset(
        dataset,
        indices
    )

    loader = DataLoader(
        subset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        collate_fn=multitask_collate_fn
    )

    output_dir = Path(
        f"reports/v3/hybrid/"
        f"n{count}_beam{args.beam_width}"
        f"_candidates{args.candidates}"
        f"_{args.checkpoint}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    names = (
        list(CHECKPOINTS)
        if args.checkpoint == "all"
        else [args.checkpoint]
    )

    all_results = []
    timings = []

    print("\nLIPSPEAK V3 HYBRID BENCHMARK")

    print("Device:", device)
    print("Validation samples:", count)
    print("Beam width:", args.beam_width)
    print("Position candidates:", args.candidates)
    print("Fusion coefficients:", BETAS)
    print("Test dataset: NOT LOADED")

    for name in names:

        results, timing = evaluate_checkpoint(
            name,
            loader,
            device,
            args.beam_width,
            args.candidates,
            output_dir
        )

        all_results.extend(results)
        timings.append(timing)

    ranking = pd.DataFrame(
        all_results
    ).sort_values(
        [
            "wer",
            "cer",
            "sentence_accuracy"
        ],
        ascending=[
            True,
            True,
            False
        ]
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "rank",
        range(1, len(ranking) + 1)
    )

    ranking.to_csv(
        output_dir / "hybrid_ranking.csv",
        index=False
    )

    pd.DataFrame(timings).to_csv(
        output_dir / "timing.csv",
        index=False
    )

    # Convert NaN values to JSON null.
    ranked_records = json.loads(
        ranking.to_json(orient="records")
    )

    best = ranked_records[0]

    best_hybrid = next(
        result
        for result in ranked_records
        if result["decoder"].startswith(
            "hybrid_beta_"
        )
    )

    summary = {
        "dataset_version": "v3",
        "dataset": "validation",
        "samples": count,
        "device": str(device),
        "beam_width": args.beam_width,
        "candidate_count": args.candidates,
        "selection_metric": "wer",
        "checkpoints_evaluated": names,
        "fusion_coefficients": BETAS,
        "best_configuration": best,
        "best_hybrid_configuration":
            best_hybrid,
        "top_10_configurations":
            ranked_records[:10],
        "timings": timings,
        "test_dataset_loaded": False
    }

    with open(
        output_dir / "hybrid_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nTOP 10 CONFIGURATIONS\n")

    print(
        ranking[
            [
                "rank",
                "checkpoint",
                "epoch",
                "decoder",
                "wer",
                "cer",
                "sentence_accuracy"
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
