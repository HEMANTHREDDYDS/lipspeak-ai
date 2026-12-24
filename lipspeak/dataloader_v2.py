
import random

import numpy as np
import torch

from torch.utils.data import DataLoader

from lipspeak.dataset_v2 import LipSpeakDatasetV2

from lipspeak.dataloader import ctc_collate_fn


DEFAULT_PATHS = {

    "train":
        "data/processed/v2/splits/train_encoded.csv",

    "validation":
        "data/processed/v2/splits/validation_encoded.csv",

    "test":
        "data/processed/v2/splits/test_encoded.csv"

}


def seed_worker(worker_id):

    worker_seed = (
        torch.initial_seed() % (2 ** 32)
    )

    np.random.seed(worker_seed)

    random.seed(worker_seed)


def create_dataloaders_v2(
    batch_size=4,
    num_workers=0,
    augmentation="basic",
    seed=42,
    paths=None,
    include_test=False
):

    if paths is None:

        paths = DEFAULT_PATHS

    train_dataset = LipSpeakDatasetV2(

        paths["train"],

        augmentation=augmentation
    )

    validation_dataset = LipSpeakDatasetV2(

        paths["validation"],

        augmentation="none"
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

    validation_loader = DataLoader(

        validation_dataset,

        shuffle=False,

        **common_options
    )

    test_loader = None

    if include_test:

        test_dataset = LipSpeakDatasetV2(

            paths["test"],

            augmentation="none"
        )

        test_loader = DataLoader(

            test_dataset,

            shuffle=False,

            **common_options
        )

    return (
        train_loader,
        validation_loader,
        test_loader
    )


if __name__ == "__main__":

    train, validation, test = (
        create_dataloaders_v2(
            batch_size=4,
            num_workers=0,
            augmentation="basic"
        )
    )

    batch = next(iter(train))

    print("\nTraining batches:", len(train))

    print("Validation batches:", len(validation))

    print("Video shape:", batch["videos"].shape)

    print("Targets shape:", batch["targets"].shape)

    print("Input lengths:", batch["input_lengths"])

    print("Target lengths:", batch["target_lengths"])

    assert batch["videos"].shape == (
        4, 1, 75, 64, 128
    )

    assert (
        batch["target_lengths"].sum().item()
        == batch["targets"].numel()
    )

    print("\nV2 DataLoader validation: PASSED")
