
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from tqdm import tqdm
from torch.utils.data import DataLoader, Subset

from lipspeak.model import LipSpeakNet
from lipspeak.dataset_v2 import LipSpeakDatasetV2
from lipspeak.dataloader import ctc_collate_fn

from lipspeak.decoder import (
    GreedyCTCDecoder,
    calculate_metrics
)

from lipspeak.beam_decoder import (
    CTCBeamSearchDecoder
)

from lipspeak.grid_grammar import (
    is_valid_sentence
)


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

    return " ".join(text.lower().split())


@torch.inference_mode()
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
        "--checkpoint",
        choices=["best", "last"],
        default="best"
    )

    args = parser.parse_args()

    if args.limit <= 0:
        raise ValueError("Limit must be positive.")

    if args.beam_width <= 0:
        raise ValueError("Beam width must be positive.")

    device = select_device()

    checkpoint_paths = {
        "best": (
            "experiments/v2_baseline/models/"
            "best_model_epoch32.pt"
        ),
        "last": (
            "experiments/v2_baseline/models/"
            "last_model_epoch40.pt"
        )
    }

    checkpoint_path = Path(
        checkpoint_paths[args.checkpoint]
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    config = checkpoint["config"]["model"]

    model = LipSpeakNet(
        vocab_size=config["vocab_size"],
        cnn_channels=config["cnn_channels"],
        feature_dim=config["feature_dim"],
        lstm_hidden_size=config["lstm_hidden_size"],
        lstm_layers=config["lstm_layers"],
        dropout=config["dropout"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    dataset = LipSpeakDatasetV2(
        metadata_path=(
            "data/processed/v2/splits/"
            "validation_encoded.csv"
        ),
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

    subset = Subset(dataset, indices)

    loader = DataLoader(
        subset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        collate_fn=ctc_collate_fn
    )

    decoders = {

        "greedy": GreedyCTCDecoder(),

        "beam": CTCBeamSearchDecoder(
            beam_width=args.beam_width,
            grammar_constrained=False
        ),

        "grammar_beam": CTCBeamSearchDecoder(
            beam_width=args.beam_width,
            grammar_constrained=True
        )
    }

    all_predictions = {
        name: [] for name in decoders
    }

    decoding_times = {
        name: 0.0 for name in decoders
    }

    references = []
    records = []

    model_seconds = 0.0

    print("\nLIPSPEAK V2 DECODER COMPARISON")

    print("Device:", device)
    print("Checkpoint:", checkpoint_path)
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Validation samples:", sample_count)
    print("Beam width:", args.beam_width)
    print("Test dataset: NOT LOADED")

    for batch in tqdm(
        loader,
        desc="Comparing decoders"
    ):

        videos = batch["videos"].to(device)

        synchronize(device)

        start = time.perf_counter()

        logits = model(videos)

        synchronize(device)

        model_seconds += (
            time.perf_counter() - start
        )

        # Transfer logits once so decoder timing
        # excludes repeated GPU-to-CPU transfers.

        logits = logits.float().cpu()

        actual = [
            normalize(text)
            for text in batch["transcripts"]
        ]

        references.extend(actual)

        batch_results = {}

        for name, decoder in decoders.items():

            start = time.perf_counter()

            predictions = decoder.decode(logits)

            decoding_times[name] += (
                time.perf_counter() - start
            )

            predictions = [
                normalize(text)
                for text in predictions
            ]

            batch_results[name] = predictions

            all_predictions[name].extend(
                predictions
            )

        for index, transcript in enumerate(actual):

            row = {

                "video_id":
                    batch["video_ids"][index],

                "speaker_id":
                    batch["speaker_ids"][index],

                "actual": transcript
            }

            for name in decoders:

                prediction = (
                    batch_results[name][index]
                )

                row[name] = prediction

                row[f"{name}_correct"] = (
                    prediction == transcript
                )

                row[f"{name}_valid"] = (
                    is_valid_sentence(prediction)
                )

            records.append(row)

    results = []

    for name, predictions in all_predictions.items():

        metrics = calculate_metrics(
            references,
            predictions
        )

        valid_count = sum(
            is_valid_sentence(text)
            for text in predictions
        )

        correct_count = sum(
            actual == predicted
            for actual, predicted in zip(
                references,
                predictions
            )
        )

        results.append({

            "decoder": name,

            "samples": sample_count,

            "wer": metrics["wer"],

            "cer": metrics["cer"],

            "sentence_accuracy":
                metrics["sentence_accuracy"],

            "valid_sentence_rate":
                valid_count / sample_count,

            "correct_sentences":
                correct_count,

            "decoding_seconds":
                decoding_times[name],

            "seconds_per_video":
                decoding_times[name] / sample_count
        })

    output_dir = Path(
        "reports/v2/decoding"
    ) / (
        f"epoch{checkpoint['epoch']}_"
        f"n{sample_count}_"
        f"beam{args.beam_width}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(records).to_csv(
        output_dir / "decoder_predictions.csv",
        index=False
    )

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        output_dir / "decoder_comparison.csv",
        index=False
    )

    summary = {

        "dataset_version": "v2",

        "dataset": "validation",

        "checkpoint": str(checkpoint_path),

        "checkpoint_epoch": checkpoint["epoch"],

        "samples": sample_count,

        "beam_width": args.beam_width,

        "device": str(device),

        "model_forward_seconds": model_seconds,

        "results": results
    }

    with open(
        output_dir / "decoder_summary.json",
        "w"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nDECODER COMPARISON")

    display = comparison.copy()

    for column in [
        "wer",
        "cer",
        "sentence_accuracy",
        "valid_sentence_rate"
    ]:

        display[column] = (
            display[column] * 100
        ).round(2)

    print(
        display[
            [
                "decoder",
                "wer",
                "cer",
                "sentence_accuracy",
                "valid_sentence_rate",
                "seconds_per_video"
            ]
        ].to_string(index=False)
    )

    print("\nSUMMARY")

    print(json.dumps(summary, indent=4))

    print("\nReports saved to:", output_dir)


if __name__ == "__main__":

    main()
