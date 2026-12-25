
import json
import random
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from lipspeak.dataset import LipSpeakDataset
from lipspeak.dataloader import ctc_collate_fn
from lipspeak.model import LipSpeakNet
from lipspeak.loss import LipSpeakCTCLoss
from lipspeak.decoder import (
    GreedyCTCDecoder,
    calculate_metrics
)


def main():

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Device:", device)

    dataset = LipSpeakDataset(
        "data/processed/splits/train_encoded.csv",
        augment=False
    )

    subset = Subset(dataset, list(range(8)))

    loader = DataLoader(
        subset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
        collate_fn=ctc_collate_fn
    )

    model = LipSpeakNet(
        dropout=0.0
    ).to(device)

    # Disable CNN dropout as well
    for module in model.modules():
        if isinstance(
            module,
            (torch.nn.Dropout, torch.nn.Dropout3d)
        ):
            module.p = 0.0

    criterion = LipSpeakCTCLoss(
        blank_id=0,
        ctc_device="auto"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0
    )

    decoder = GreedyCTCDecoder()

    history = []

    for epoch in range(1, 101):

        model.train()
        total_loss = 0.0

        for batch in loader:

            optimizer.zero_grad(set_to_none=True)

            videos = batch["videos"].to(device)

            logits = model(videos)

            loss = criterion(
                logits,
                batch["targets"],
                batch["input_lengths"],
                batch["target_lengths"]
            )

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
                error_if_nonfinite=True
            )

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)

        model.eval()

        references = []
        predictions = []

        with torch.no_grad():

            for batch in loader:

                logits = model(
                    batch["videos"].to(device)
                )

                predictions.extend(
                    decoder.decode(logits)
                )

                references.extend(
                    batch["transcripts"]
                )

        metrics = calculate_metrics(
            references,
            predictions
        )

        record = {
            "epoch": epoch,
            "loss": average_loss,
            **metrics
        }

        history.append(record)

        if epoch == 1 or epoch % 5 == 0:

            print(
                f"Epoch {epoch:03d}/100 | "
                f"Loss: {average_loss:.4f} | "
                f"WER: {metrics['wer']:.2%} | "
                f"CER: {metrics['cer']:.2%} | "
                f"Accuracy: "
                f"{metrics['sentence_accuracy']:.2%}"
            )

        if metrics["sentence_accuracy"] == 1.0:

            print("\nAll eight samples memorized.")
            break

    print("\n========== FINAL PREDICTIONS ==========")

    for actual, predicted in zip(
        references,
        predictions
    ):

        print("\nActual:   ", actual)
        print("Predicted:", predicted)

    summary = {
        "samples": 8,
        "device": str(device),
        "epochs_completed": epoch,
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "final_metrics": metrics,
        "perfect_memorization": (
            metrics["sentence_accuracy"] == 1.0
        )
    }

    output = Path(
        "reports/training/overfit_summary.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output, "w") as file:
        json.dump(summary, file, indent=4)

    with open(
        "reports/training/overfit_history.json",
        "w"
    ) as file:
        json.dump(history, file, indent=4)

    print("\n========== OVERFIT SUMMARY ==========")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
