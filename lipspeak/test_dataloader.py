
import time
import json
from pathlib import Path

import torch
import torch.nn as nn

from lipspeak.dataloader import create_dataloaders


def synchronize(device):

    if device.type == "mps":

        torch.mps.synchronize()

    elif device.type == "cuda":

        torch.cuda.synchronize()


def main():

    torch.manual_seed(42)

    if torch.cuda.is_available():

        device = torch.device("cuda")

    elif torch.backends.mps.is_available():

        device = torch.device("mps")

    else:

        device = torch.device("cpu")

    print("Selected device:", device)

    train, val, test = create_dataloaders(
        batch_size=4,
        num_workers=0
    )

    # DataLoader benchmark

    start = time.perf_counter()

    samples = 0

    for index, batch in enumerate(train):

        samples += batch["videos"].shape[0]

        if index == 19:

            break

    elapsed = time.perf_counter() - start

    throughput = samples / elapsed

    print("\n========== PERFORMANCE ==========")

    print("Loaded samples:", samples)
    print("Elapsed seconds:", round(elapsed, 3))
    print("Samples per second:", round(throughput, 2))

    batch = next(iter(train))

    videos = batch["videos"].to(device)

    print("\n========== GPU TEST ==========")

    print("Video device:", videos.device)
    print("Video shape:", videos.shape)

    # Lightweight Conv3D test

    conv = nn.Conv3d(
        in_channels=1,
        out_channels=8,
        kernel_size=3,
        padding=1,
        stride=(1, 2, 2)
    ).to(device)

    synchronize(device)

    start = time.perf_counter()

    features = conv(videos)

    synchronize(device)

    gpu_time = time.perf_counter() - start

    print("Conv3D output:", features.shape)
    print("Conv3D time:", round(gpu_time, 4))
    print("Conv3D test: PASSED")

    # Reduce spatial dimensions
    features = features.mean(dim=(-1, -2))

    # (B, C, T) -> (T, B, C)
    features = features.permute(2, 0, 1)

    classifier = nn.Linear(
        8,
        28
    ).to(device)

    ctc_loss = nn.CTCLoss(
        blank=0,
        reduction="mean",
        zero_infinity=False
    )

    ctc_device = str(device)

    def compute_loss(loss_device):

        logits = classifier(features)

        log_probs = logits.log_softmax(dim=-1)

        return ctc_loss(
            log_probs.to(loss_device),
            batch["targets"].to(loss_device),
            batch["input_lengths"].cpu(),
            batch["target_lengths"].cpu()
        )

    try:

        loss = compute_loss(device)

        loss.backward()

        print("\nNative device CTC: PASSED")

    except (RuntimeError, NotImplementedError) as error:

        if device.type == "cpu":

            raise

        print("\nNative device CTC unavailable:")
        print(str(error)[:300])

        print("Testing CPU CTC fallback...")

        conv.zero_grad(set_to_none=True)
        classifier.zero_grad(set_to_none=True)

        # Rebuild graph after a possible backward failure
        features = conv(videos)
        features = features.mean(dim=(-1, -2))
        features = features.permute(2, 0, 1)

        loss = compute_loss("cpu")

        loss.backward()

        ctc_device = "cpu"

        print("CPU CTC fallback: PASSED")

    assert torch.isfinite(loss).item()

    assert conv.weight.grad is not None

    assert torch.isfinite(
        conv.weight.grad
    ).all().item()

    gradient_norm = conv.weight.grad.norm().item()

    assert gradient_norm > 0

    print("CTC loss:", loss.item())
    print("Gradient norm:", gradient_norm)
    print("Gradient propagation: PASSED")

    summary = {
        "device": str(device),
        "ctc_device": ctc_device,
        "batch_size": 4,
        "num_workers": 0,
        "training_batches": len(train),
        "validation_batches": len(val),
        "testing_batches": len(test),
        "dataloader_samples_per_second": throughput,
        "conv3d_seconds": gpu_time,
        "ctc_loss": loss.item(),
        "gradient_norm": gradient_norm,
        "status": "passed"
    }

    output = Path(
        "reports/dataloader_summary.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output, "w") as file:

        json.dump(summary, file, indent=4)

    print("\n========== FINAL SUMMARY ==========")

    print(json.dumps(summary, indent=4))

    print("\nAll DataLoader and hardware tests passed!")


if __name__ == "__main__":

    main()
