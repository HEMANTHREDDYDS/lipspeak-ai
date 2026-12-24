
from pathlib import Path
import random

import numpy as np
import torch

from torch.utils.data import DataLoader

from lipspeak.dataset import LipSpeakDataset


SPLIT_DIR = Path("data/processed/splits")


def ctc_collate_fn(batch):

    videos = torch.stack([
        sample["video"]
        for sample in batch
    ])

    targets = torch.cat([
        sample["target"]
        for sample in batch
    ])

    input_lengths = torch.tensor([
        sample["input_length"]
        for sample in batch
    ], dtype=torch.long)

    target_lengths = torch.tensor([
        sample["target_length"]
        for sample in batch
    ], dtype=torch.long)

    transcripts = [
        sample["transcript"]
        for sample in batch
    ]

    speaker_ids = [
        sample["speaker_id"]
        for sample in batch
    ]

    video_ids = [
        sample["video_id"]
        for sample in batch
    ]

    return {
        "videos": videos,
        "targets": targets,
        "input_lengths": input_lengths,
        "target_lengths": target_lengths,
        "transcripts": transcripts,
        "speaker_ids": speaker_ids,
        "video_ids": video_ids
    }


def seed_worker(worker_id):

    worker_seed = (
        torch.initial_seed() % 2**32
    )

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloaders(
    batch_size=4,
    num_workers=0,
    seed=42
):

    train_dataset = LipSpeakDataset(
        SPLIT_DIR / "train_encoded.csv",
        augment=True
    )

    val_dataset = LipSpeakDataset(
        SPLIT_DIR / "validation_encoded.csv",
        augment=False
    )

    test_dataset = LipSpeakDataset(
        SPLIT_DIR / "test_encoded.csv",
        augment=False
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    common_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "collate_fn": ctc_collate_fn,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
        "worker_init_fn": seed_worker,
        "drop_last": False
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common_options
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **common_options
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **common_options
    )

    return (
        train_loader,
        val_loader,
        test_loader
    )


def main():

    train, val, test = create_dataloaders()

    print("\n========== DATALOADER SUMMARY ==========")

    print("Training batches:", len(train))
    print("Validation batches:", len(val))
    print("Testing batches:", len(test))

    batch = next(iter(train))

    print("\n========== BATCH TEST ==========")

    print("Video shape:", batch["videos"].shape)
    print("Targets shape:", batch["targets"].shape)
    print("Input lengths:", batch["input_lengths"])
    print("Target lengths:", batch["target_lengths"])

    print("\nTranscripts:")

    for text in batch["transcripts"]:

        print(text)

    assert batch["videos"].shape == (
        4, 1, 75, 64, 128
    )

    assert (
        batch["target_lengths"].sum().item()
        == batch["targets"].numel()
    )

    print("\nDataLoader tests: PASSED")


if __name__ == "__main__":

    main()
