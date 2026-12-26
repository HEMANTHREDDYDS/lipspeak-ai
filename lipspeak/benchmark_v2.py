
import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lipspeak.model import LipSpeakNet

from lipspeak.loss import LipSpeakCTCLoss

from lipspeak.dataloader_v2 import (
    create_dataloaders_v2
)


REPORT_DIR = Path(
    "reports/v2/benchmark"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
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


def clear_memory(device):

    gc.collect()

    if device.type == "mps":

        torch.mps.empty_cache()

    elif device.type == "cuda":

        torch.cuda.empty_cache()


def allocated_memory_mb(device):

    if device.type == "mps":

        return (
            torch.mps.current_allocated_memory()
            / 1024 ** 2
        )

    if device.type == "cuda":

        return (
            torch.cuda.memory_allocated()
            / 1024 ** 2
        )

    return None


def benchmark(
    batch_size,
    device,
    augmentation,
    num_workers,
    measured_batches=30,
    warmup_batches=5
):

    random.seed(42)

    np.random.seed(42)

    torch.manual_seed(42)

    train_loader, _, _ = (
        create_dataloaders_v2(

            batch_size=batch_size,

            num_workers=num_workers,

            augmentation=augmentation,

            include_test=False
        )
    )

    model = LipSpeakNet().to(device)

    model.train()

    criterion = LipSpeakCTCLoss(

        blank_id=0,

        ctc_device="auto"
    )

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=0.0003,

        weight_decay=0.0001
    )

    accumulation_steps = max(
        1, 16 // batch_size
    )

    iterator = iter(train_loader)

    measured_samples = 0

    loss_values = []

    memory_values = []

    optimizer.zero_grad(
        set_to_none=True
    )

    total_batches = (
        warmup_batches + measured_batches
    )

    start_time = None

    for step in range(total_batches):

        if step == warmup_batches:

            synchronize(device)

            start_time = time.perf_counter()

        batch = next(iterator)

        videos = batch["videos"].to(device)

        logits = model(videos)

        loss = criterion(

            logits,

            batch["targets"],

            batch["input_lengths"],

            batch["target_lengths"]
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite training loss"
            )

        group_start = (
            step // accumulation_steps
        ) * accumulation_steps

        group_size = min(

            accumulation_steps,

            total_batches - group_start
        )

        (
            loss / group_size
        ).backward()

        if (

            (step + 1) % accumulation_steps == 0

            or step + 1 == total_batches

        ):

            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                max_norm=5.0,

                error_if_nonfinite=True
            )

            optimizer.step()

            optimizer.zero_grad(
                set_to_none=True
            )

        synchronize(device)

        if step >= warmup_batches:

            measured_samples += videos.shape[0]

            loss_values.append(
                loss.item()
            )

            memory = allocated_memory_mb(
                device
            )

            if memory is not None:

                memory_values.append(memory)

    synchronize(device)

    elapsed = (
        time.perf_counter() - start_time
    )

    throughput = (
        measured_samples / elapsed
    )

    estimated_training_minutes = (

        len(train_loader.dataset)

        / throughput

        / 60
    )

    result = {

        "batch_size": batch_size,

        "num_workers": num_workers,

        "augmentation": augmentation,

        "device": str(device),

        "accumulation_steps":
            accumulation_steps,

        "effective_batch_size":
            batch_size * accumulation_steps,

        "measured_batches":
            measured_batches,

        "measured_samples":
            measured_samples,

        "elapsed_seconds":
            elapsed,

        "samples_per_second":
            throughput,

        "average_loss":
            float(np.mean(loss_values)),

        "max_observed_allocated_memory_mb": (

            max(memory_values)

            if memory_values

            else None
        ),

        "estimated_training_minutes_per_epoch":
            estimated_training_minutes,

        "status": "passed"

    }

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--batch-sizes",

        nargs="+",

        type=int,

        default=[4, 8, 16]
    )

    parser.add_argument(

        "--workers",

        type=int,

        default=0
    )

    parser.add_argument(

        "--augmentation",

        choices=[
            "none",
            "basic",
            "advanced"
        ],

        default="basic"
    )

    parser.add_argument(

        "--batches",

        type=int,

        default=30
    )

    args = parser.parse_args()

    if args.batches <= 0:

        parser.error(
            "--batches must be positive"
        )

    if args.workers < 0:

        parser.error(
            "--workers cannot be negative"
        )

    if any(
        size not in [4, 8, 16]
        for size in args.batch_sizes
    ):

        parser.error(
            "Supported batch sizes: 4, 8, 16"
        )

    device = select_device()

    print("\nDevice:", device)

    results = []

    for batch_size in args.batch_sizes:

        print(
            f"\nBenchmarking batch size {batch_size}"
        )

        try:

            result = benchmark(

                batch_size=batch_size,

                device=device,

                augmentation=args.augmentation,

                num_workers=args.workers,

                measured_batches=args.batches
            )

            results.append(result)

            print(
                json.dumps(result, indent=4)
            )

        except RuntimeError as error:

            results.append({

                "batch_size": batch_size,

                "num_workers": args.workers,

                "augmentation": args.augmentation,

                "status": "failed",

                "error": str(error)

            })

            print(
                "Benchmark failed:",
                error
            )

        finally:

            clear_memory(device)

    prefix = (

        f"{args.augmentation}"
        f"_workers{args.workers}"
    )

    pd.DataFrame(results).to_csv(

        REPORT_DIR / f"{prefix}_benchmark.csv",

        index=False
    )

    successful = [

        result

        for result in results

        if result["status"] == "passed"

    ]

    best = (

        max(

            successful,

            key=lambda result:
                result["samples_per_second"]
        )

        if successful

        else None
    )

    summary = {

        "device": str(device),

        "results": results,

        "fastest_configuration": best

    }

    with open(

        REPORT_DIR / f"{prefix}_summary.json",

        "w"

    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n========== BENCHMARK SUMMARY ==========")

    print(
        json.dumps(summary, indent=4)
    )

    if best is None:

        raise RuntimeError(
            "No benchmark configuration passed."
        )


if __name__ == "__main__":

    main()
