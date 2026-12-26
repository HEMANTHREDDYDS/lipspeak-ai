
import json
from pathlib import Path

import pandas as pd
import torch

from tqdm import tqdm
from torch.utils.data import DataLoader
from jiwer import wer, cer

from lipspeak.model import LipSpeakNet
from lipspeak.dataset import LipSpeakDataset
from lipspeak.dataloader import ctc_collate_fn
from lipspeak.decoder import (
    GreedyCTCDecoder,
    calculate_metrics
)


CHECKPOINT = Path(
    "models/baseline/best_model_epoch40.pt"
)

OUTPUT = Path("reports/evaluation/validation")

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)


def select_device():

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


@torch.inference_mode()
def main():

    device = select_device()

    print("Evaluation device:", device)

    # Load trusted baseline checkpoint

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
        lstm_hidden_size=config["lstm_hidden_size"],
        lstm_layers=config["lstm_layers"],
        dropout=config["dropout"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Loaded checkpoint epoch:", checkpoint["epoch"])

    # Validation dataset only

    dataset = LipSpeakDataset(
        "data/processed/splits/validation_encoded.csv",
        augment=False
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        collate_fn=ctc_collate_fn
    )

    decoder = GreedyCTCDecoder()

    records = []

    all_references = []
    all_predictions = []

    # Generate predictions

    for batch in tqdm(
        loader,
        desc="Evaluating validation dataset"
    ):

        videos = batch["videos"].to(device)

        logits = model(videos)

        predictions = decoder.decode(logits)

        for index, prediction in enumerate(predictions):

            actual = " ".join(
                batch["transcripts"][index].lower().split()
            )

            prediction = " ".join(
                prediction.lower().split()
            )

            all_references.append(actual)

            all_predictions.append(prediction)

            records.append({
                "video_id": batch["video_ids"][index],
                "speaker_id": batch["speaker_ids"][index],
                "actual": actual,
                "predicted": prediction,
                "wer": float(wer(actual, prediction)),
                "cer": float(cer(actual, prediction)),
                "exact_match": actual == prediction,
                "actual_word_count": len(actual.split()),
                "predicted_word_count": len(
                    prediction.split()
                )
            })

    # Corpus-level metrics

    metrics = calculate_metrics(
        all_references,
        all_predictions
    )

    df = pd.DataFrame(records)

    # Save complete predictions

    df.to_csv(
        OUTPUT / "validation_predictions.csv",
        index=False
    )

    # Save perfect predictions

    correct = df[df["exact_match"]]

    correct.to_csv(
        OUTPUT / "correct_predictions.csv",
        index=False
    )

    # Save incorrect predictions

    incorrect = df[~df["exact_match"]]

    incorrect.to_csv(
        OUTPUT / "incorrect_predictions.csv",
        index=False
    )

    # Save worst predictions

    worst = df.sort_values(
        "cer",
        ascending=False
    ).head(50)

    worst.to_csv(
        OUTPUT / "worst_predictions.csv",
        index=False
    )

    # Save evaluation summary

    summary = {
        "model": "LipSpeakNet",
        "checkpoint_epoch": checkpoint["epoch"],
        "dataset": "validation",
        "samples": len(df),
        "device": str(device),
        "decoder": "greedy_ctc",
        "wer": float(metrics["wer"]),
        "cer": float(metrics["cer"]),
        "sentence_accuracy": float(
            metrics["sentence_accuracy"]
        ),
        "correct_sentences": int(
            df["exact_match"].sum()
        ),
        "incorrect_sentences": int(
            (~df["exact_match"]).sum()
        ),
        "empty_predictions": int(
            (df["predicted"] == "").sum()
        ),
        "average_predicted_words": float(
            df["predicted_word_count"].mean()
        )
    }

    with open(
        OUTPUT / "evaluation_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n========== EVALUATION SUMMARY ==========")

    print(json.dumps(summary, indent=4))

    print("\n========== SAMPLE PREDICTIONS ==========")

    for row in df.sample(
        n=min(10, len(df)),
        random_state=42
    ).itertuples():

        print("\nActual:   ", row.actual)
        print("Predicted:", row.predicted)
        print("CER:      ", f"{row.cer:.2%}")

    print("\nReports saved to:", OUTPUT)


if __name__ == "__main__":
    main()
