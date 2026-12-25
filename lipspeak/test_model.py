
import json
import random
import time

from pathlib import Path

import numpy as np
import torch

from lipspeak.model import (
    LipSpeakNet,
    count_parameters
)

from lipspeak.dataloader import create_dataloaders
from lipspeak.loss import LipSpeakCTCLoss

from lipspeak.decoder import (
    GreedyCTCDecoder,
    calculate_metrics
)


def synchronize(device):

    if device.type == "mps":

        torch.mps.synchronize()

    elif device.type == "cuda":

        torch.cuda.synchronize()


def main():

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    with open("configs/training.json") as file:

        config = json.load(file)

    model_config = config["model"]
    training_config = config["training"]

    if torch.cuda.is_available():

        device = torch.device("cuda")

    elif torch.backends.mps.is_available():

        device = torch.device("mps")

    else:

        device = torch.device("cpu")

    print("Selected device:", device)

    model = LipSpeakNet(

        vocab_size=model_config["vocab_size"],

        cnn_channels=model_config["cnn_channels"],

        feature_dim=model_config["feature_dim"],

        lstm_hidden_size=model_config[
            "lstm_hidden_size"
        ],

        lstm_layers=model_config["lstm_layers"],

        dropout=model_config["dropout"]

    ).to(device)

    print("\n========== MODEL PARAMETERS ==========")

    parameter_summary = count_parameters(model)

    print(json.dumps(parameter_summary, indent=4))

    train_loader, val_loader, test_loader = (
        create_dataloaders(
            batch_size=training_config["batch_size"],
            num_workers=training_config["num_workers"]
        )
    )

    criterion = LipSpeakCTCLoss(

        blank_id=training_config["blank_id"],

        ctc_device=training_config["ctc_device"]
    )

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=training_config["learning_rate"],

        weight_decay=training_config["weight_decay"]
    )

    decoder = GreedyCTCDecoder()

    batch = next(iter(train_loader))

    videos = batch["videos"].to(device)

    print("\n========== FORWARD PASS ==========")

    model.train()

    optimizer.zero_grad(set_to_none=True)

    synchronize(device)

    start = time.perf_counter()

    logits = model(videos)

    synchronize(device)

    forward_time = time.perf_counter() - start

    print("Input shape:", videos.shape)
    print("Output shape:", logits.shape)

    print(
        "Forward time:",
        round(forward_time, 4),
        "seconds"
    )

    assert logits.shape == (
        videos.shape[0],
        75,
        28
    )

    assert torch.isfinite(logits).all().item()

    print("\n========== CTC LOSS ==========")

    loss = criterion(

        logits,

        batch["targets"],

        batch["input_lengths"],

        batch["target_lengths"]
    )

    print("CTC loss:", loss.item())

    assert torch.isfinite(loss).item()

    print("\n========== BACKWARD PASS ==========")

    synchronize(device)

    start = time.perf_counter()

    loss.backward()

    gradient_norm = torch.nn.utils.clip_grad_norm_(

        model.parameters(),

        max_norm=training_config["gradient_clip"],

        error_if_nonfinite=True
    )

    optimizer.step()

    synchronize(device)

    backward_time = time.perf_counter() - start

    print("Gradient norm:", gradient_norm.item())

    print(
        "Backward + optimizer time:",
        round(backward_time, 4),
        "seconds"
    )

    assert gradient_norm.item() > 0

    print("\n========== PREDICTION TEST ==========")

    model.eval()

    with torch.no_grad():

        predictions = decoder.decode(
            model(videos)
        )

    references = batch["transcripts"]

    for reference, prediction in zip(
        references,
        predictions
    ):

        print("\nActual:   ", reference)
        print("Predicted:", repr(prediction))

    metrics = calculate_metrics(
        references,
        predictions
    )

    print("\n========== INITIAL METRICS ==========")

    print(json.dumps(metrics, indent=4))

    memory_mb = None

    if device.type == "mps":

        memory_mb = (
            torch.mps.current_allocated_memory()
            / 1024**2
        )

        print(
            "\nCurrent MPS memory:",
            round(memory_mb, 2),
            "MiB"
        )

    summary = {

        "model": "LipSpeakNet",

        "device": str(device),

        "input_shape": list(videos.shape),

        "output_shape": list(logits.shape),

        **parameter_summary,

        "ctc_loss": loss.item(),

        "gradient_norm": gradient_norm.item(),

        "forward_seconds": forward_time,

        "backward_optimizer_seconds": backward_time,

        "current_mps_memory_mib": memory_mb,

        "initial_batch_metrics": metrics,

        "status": "passed"
    }

    output = Path(
        "reports/model/model_summary.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output, "w") as file:

        json.dump(summary, file, indent=4)

    print("\n========== FINAL MODEL SUMMARY ==========")

    print(json.dumps(summary, indent=4))

    print("\nAll model integration tests passed!")


if __name__ == "__main__":

    main()
