
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
import matplotlib.pyplot as plt

from tqdm import tqdm
from torch.utils.data import DataLoader, Subset

from lipspeak.model import LipSpeakNet
from lipspeak.dataset_v2 import LipSpeakDatasetV2
from lipspeak.dataloader import ctc_collate_fn
from lipspeak.decoder import calculate_metrics
from lipspeak.beam_decoder import CTCBeamSearchDecoder
from lipspeak.grid_grammar import is_valid_sentence


CHECKPOINT_32 = Path(
    "experiments/v2_baseline/models/"
    "best_model_epoch32.pt"
)

CHECKPOINT_40 = Path(
    "experiments/v2_baseline/models/"
    "last_model_epoch40.pt"
)

VALIDATION_PATH = Path(
    "data/processed/v2/splits/"
    "validation_encoded.csv"
)

WEIGHTS = [1.0, 0.75, 0.5, 0.25, 0.0]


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


def load_model(path, device, expected_epoch):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    if checkpoint["epoch"] != expected_epoch:
        raise RuntimeError(
            f"Unexpected checkpoint epoch: {path}"
        )

    config = checkpoint["config"]["model"]

    model = LipSpeakNet(
        vocab_size=config["vocab_size"],
        cnn_channels=config["cnn_channels"],
        feature_dim=config["feature_dim"],
        lstm_hidden_size=config["lstm_hidden_size"],
        lstm_layers=config["lstm_layers"],
        dropout=config["dropout"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    print(
        f"Loaded epoch {checkpoint['epoch']}: {path}"
    )

    return model


def normalize(text):

    return " ".join(text.lower().split())


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--beam-width",
        type=int,
        default=10
    )

    args = parser.parse_args()

    if args.limit <= 0 or args.beam_width <= 0:
        raise ValueError(
            "Limit and beam width must be positive."
        )

    device = select_device()

    model32 = load_model(
        CHECKPOINT_32,
        device,
        expected_epoch=32
    )

    model40 = load_model(
        CHECKPOINT_40,
        device,
        expected_epoch=40
    )

    dataset = LipSpeakDatasetV2(
        metadata_path=str(VALIDATION_PATH),
        augmentation="none"
    )

    sample_count = min(
        args.limit,
        len(dataset)
    )

    generator = torch.Generator()
    generator.manual_seed(42)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:sample_count].tolist()

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=16,
        shuffle=False,
        num_workers=0,
        collate_fn=ctc_collate_fn
    )

    decoder = CTCBeamSearchDecoder(
        beam_width=args.beam_width,
        grammar_constrained=True
    )

    predictions = {
        weight: []
        for weight in WEIGHTS
    }

    decoding_times = {
        weight: 0.0
        for weight in WEIGHTS
    }

    model_times = {
        "epoch32": 0.0,
        "epoch40": 0.0
    }

    references = []
    records = []

    print("\nLIPSPEAK V2 ENSEMBLE EXPERIMENT")
    print("Device:", device)
    print("Validation samples:", sample_count)
    print("Beam width:", args.beam_width)
    print("Test dataset: NOT LOADED")

    for batch in tqdm(
        loader,
        desc="Evaluating ensembles"
    ):

        if set(batch["speaker_ids"]) != {"s5"}:
            raise RuntimeError(
                "Expected validation speaker s5."
            )

        videos = batch["videos"].to(device)

        synchronize(device)
        start = time.perf_counter()

        logits32 = model32(videos)

        synchronize(device)

        model_times["epoch32"] += (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        logits40 = model40(videos)

        synchronize(device)

        model_times["epoch40"] += (
            time.perf_counter() - start
        )

        # Convert logits to character probabilities.

        probs32 = torch.softmax(
            logits32.float().cpu(),
            dim=-1
        )

        probs40 = torch.softmax(
            logits40.float().cpu(),
            dim=-1
        )

        actual = [
            normalize(text)
            for text in batch["transcripts"]
        ]

        references.extend(actual)

        batch_predictions = {}

        for weight in WEIGHTS:

            start = time.perf_counter()

            combined_probs = (
                weight * probs32
                + (1.0 - weight) * probs40
            )

            # Decoder expects logits.
            # Log probabilities are compatible
            # with its internal log_softmax.

            combined_logits = torch.log(
                combined_probs.clamp_min(1e-12)
            )

            decoded = decoder.decode(
                combined_logits
            )

            decoding_times[weight] += (
                time.perf_counter() - start
            )

            decoded = [
                normalize(text)
                for text in decoded
            ]

            predictions[weight].extend(
                decoded
            )

            batch_predictions[weight] = decoded

        for i, transcript in enumerate(actual):

            row = {
                "video_id": batch["video_ids"][i],
                "speaker_id": batch["speaker_ids"][i],
                "actual": transcript
            }

            for weight in WEIGHTS:

                name = (
                    f"ensemble_{int(weight * 100)}_"
                    f"{int((1 - weight) * 100)}"
                )

                prediction = batch_predictions[
                    weight
                ][i]

                row[name] = prediction

                row[f"{name}_correct"] = (
                    prediction == transcript
                )

            records.append(row)

    results = []

    for weight in WEIGHTS:

        predicted = predictions[weight]

        metrics = calculate_metrics(
            references,
            predicted
        )

        valid_count = sum(
            is_valid_sentence(text)
            for text in predicted
        )

        correct_count = sum(
            actual == hypothesis
            for actual, hypothesis in zip(
                references,
                predicted
            )
        )

        if weight == 1.0:

            forward_seconds = model_times[
                "epoch32"
            ]

            models_required = 1

        elif weight == 0.0:

            forward_seconds = model_times[
                "epoch40"
            ]

            models_required = 1

        else:

            forward_seconds = sum(
                model_times.values()
            )

            models_required = 2

        total_seconds = (
            forward_seconds
            + decoding_times[weight]
        )

        results.append({

            "epoch32_weight": weight,

            "epoch40_weight": 1.0 - weight,

            "models_required": models_required,

            "samples": sample_count,

            "wer": metrics["wer"],

            "cer": metrics["cer"],

            "sentence_accuracy":
                metrics["sentence_accuracy"],

            "correct_sentences": correct_count,

            "valid_sentence_rate":
                valid_count / sample_count,

            "model_forward_seconds":
                forward_seconds,

            "decoding_seconds":
                decoding_times[weight],

            "estimated_processing_ms":
                total_seconds
                / sample_count
                * 1000
        })

    ranked = pd.DataFrame(results)

    ranked = ranked.sort_values(

        [
            "wer",
            "cer",
            "sentence_accuracy",
            "estimated_processing_ms"
        ],

        ascending=[
            True,
            True,
            False,
            True
        ]

    ).reset_index(drop=True)

    ranked.insert(
        0,
        "rank",
        range(1, len(ranked) + 1)
    )

    output_dir = Path(
        "reports/v2/ensemble"
    ) / (
        f"n{sample_count}_"
        f"beam{args.beam_width}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    ranked.to_csv(
        output_dir / "ensemble_ranking.csv",
        index=False
    )

    pd.DataFrame(records).to_csv(
        output_dir / "ensemble_predictions.csv",
        index=False
    )

    best = ranked.iloc[0].to_dict()

    summary = {

        "dataset_version": "v2",

        "dataset": "validation",

        "samples": sample_count,

        "beam_width": args.beam_width,

        "decoder": "grammar_beam",

        "device": str(device),

        "checkpoint_32": str(CHECKPOINT_32),

        "checkpoint_40": str(CHECKPOINT_40),

        "selection_metric": "wer",

        "best_configuration": best,

        "results": ranked.to_dict(
            orient="records"
        ),

        "test_dataset_loaded": False
    }

    with open(
        output_dir / "ensemble_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # Generate comparison charts.

    plot_df = ranked.sort_values(
        "epoch32_weight",
        ascending=False
    )

    labels = [

        f"{int(w * 100)}/"
        f"{int((1 - w) * 100)}"

        for w in plot_df["epoch32_weight"]
    ]

    charts = [

        (
            "wer",
            "Word Error Rate (%)",
            "ensemble_wer.png",
            100
        ),

        (
            "cer",
            "Character Error Rate (%)",
            "ensemble_cer.png",
            100
        ),

        (
            "sentence_accuracy",
            "Sentence Accuracy (%)",
            "ensemble_accuracy.png",
            100
        ),

        (
            "estimated_processing_ms",
            "Estimated Processing Time (ms)",
            "ensemble_latency.png",
            1
        )
    ]

    for column, title, filename, scale in charts:

        plt.figure(figsize=(9, 5))

        bars = plt.bar(
            labels,
            plot_df[column] * scale
        )

        plt.bar_label(
            bars,
            fmt="%.2f",
            padding=3
        )

        plt.title(f"LipSpeak V2 - {title}")

        plt.xlabel(
            "Epoch 32 / Epoch 40 weight (%)"
        )

        plt.ylabel(title)
        plt.margins(y=0.15)
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()

        plt.savefig(
            output_dir / filename,
            dpi=160
        )

        plt.close()

    display = ranked.copy()

    for column in [
        "wer",
        "cer",
        "sentence_accuracy",
        "valid_sentence_rate"
    ]:

        display[column] = (
            display[column] * 100
        ).round(2)

    print("\nENSEMBLE RANKING\n")

    print(
        display[
            [
                "rank",
                "epoch32_weight",
                "epoch40_weight",
                "wer",
                "cer",
                "sentence_accuracy",
                "estimated_processing_ms"
            ]
        ].to_string(index=False)
    )

    print("\nBEST CONFIGURATION\n")
    print(json.dumps(best, indent=4))

    print("\nEnsemble evaluation completed.")
    print("Reports saved to:", output_dir)


if __name__ == "__main__":
    main()
