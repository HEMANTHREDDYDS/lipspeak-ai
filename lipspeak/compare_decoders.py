
import argparse
import json
import time

from pathlib import Path

import pandas as pd
import torch

from tqdm import tqdm

from torch.utils.data import (
    DataLoader,
    Subset
)

from lipspeak.model import LipSpeakNet

from lipspeak.dataset import LipSpeakDataset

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


CHECKPOINT = Path(
    "models/baseline/best_model_epoch40.pt"
)


def select_device():

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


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
        default=25
    )

    args = parser.parse_args()

    if args.limit < 1:
        raise ValueError("Limit must be positive")

    output = Path(
        f"reports/decoding/"
        f"n{args.limit}_beam{args.beam_width}"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    device = select_device()

    print("Device:", device)

    # Load trusted checkpoint

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False
    )

    config = checkpoint["config"]["model"]

    model = LipSpeakNet(
        vocab_size=config["vocab_size"],
        cnn_channels=config["cnn_channels"],
        feature_dim=config["feature_dim"],
        lstm_hidden_size=config[
            "lstm_hidden_size"
        ],
        lstm_layers=config["lstm_layers"],
        dropout=config["dropout"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])

    # Validation data only

    dataset = LipSpeakDataset(
        "data/processed/splits/validation_encoded.csv",
        augment=False
    )

    sample_count = min(
        args.limit,
        len(dataset)
    )

    if sample_count < len(dataset):

        generator = torch.Generator()

        generator.manual_seed(42)

        indices = torch.randperm(
            len(dataset),
            generator=generator
        )[:sample_count].tolist()

        dataset = Subset(
            dataset,
            indices
        )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        collate_fn=ctc_collate_fn
    )

    print("Evaluation samples:", len(dataset))

    # Initialize decoders

    decoders = {

        "greedy": GreedyCTCDecoder(),

        "beam": CTCBeamSearchDecoder(
            beam_width=args.beam_width
        ),

        "grammar_beam": CTCBeamSearchDecoder(
            beam_width=args.beam_width,
            grammar_constrained=True
        )
    }

    records = []

    decoding_times = {
        name: 0.0
        for name in decoders
    }

    # Model inference and decoding

    for batch in tqdm(
        loader,
        desc="Comparing decoders"
    ):

        videos = batch["videos"].to(device)

        logits = model(videos).float().cpu()

        batch_predictions = {}

        for name, decoder in decoders.items():

            start = time.perf_counter()

            batch_predictions[name] = (
                decoder.decode(logits)
            )

            decoding_times[name] += (
                time.perf_counter() - start
            )

        for index, actual in enumerate(
            batch["transcripts"]
        ):

            record = {
                "video_id": batch["video_ids"][index],
                "speaker_id": batch["speaker_ids"][index],
                "actual": actual
            }

            for name in decoders:

                prediction = " ".join(
                    batch_predictions[name][index]
                    .lower()
                    .split()
                )

                record[name] = prediction

                record[f"{name}_exact"] = (
                    prediction == actual
                )

                record[f"{name}_valid"] = (
                    is_valid_sentence(prediction)
                )

            records.append(record)

    df = pd.DataFrame(records)

    df.to_csv(
        output / "decoder_predictions.csv",
        index=False
    )

    # Calculate corpus-level metrics

    results = []

    references = df["actual"].tolist()

    for name in decoders:

        predictions = df[name].tolist()

        metrics = calculate_metrics(
            references,
            predictions
        )

        results.append({
            "decoder": name,
            "samples": len(df),
            "wer": float(metrics["wer"]),
            "cer": float(metrics["cer"]),
            "sentence_accuracy": float(
                metrics["sentence_accuracy"]
            ),
            "valid_sentence_rate": float(
                df[f"{name}_valid"].mean()
            ),
            "correct_sentences": int(
                df[f"{name}_exact"].sum()
            ),
            "decoding_seconds": decoding_times[name],
            "seconds_per_video": (
                decoding_times[name] / len(df)
            )
        })

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        output / "decoder_comparison.csv",
        index=False
    )

    summary = {
        "checkpoint_epoch": checkpoint["epoch"],
        "dataset": "validation",
        "samples": len(df),
        "beam_width": args.beam_width,
        "device": str(device),
        "results": results
    }

    with open(
        output / "decoder_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n========== DECODER COMPARISON ==========")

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
        display.to_string(index=False)
    )

    print("\n========== SAMPLE PREDICTIONS ==========")

    for row in df.head(10).itertuples():

        print("\nActual:      ", row.actual)
        print("Greedy:      ", row.greedy)
        print("Beam:        ", row.beam)
        print("Grammar Beam:", row.grammar_beam)

    print("\nReports saved to:", output)


if __name__ == "__main__":
    main()
