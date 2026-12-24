
import torch

from torch.utils.data import DataLoader

from lipspeak.dataset_v3 import LipSpeakDatasetV3

from lipspeak.dataloader import (
    ctc_collate_fn,
    seed_worker
)


def multitask_collate_fn(batch):

    output = ctc_collate_fn(batch)

    output["position_targets"] = torch.stack(

        [
            sample["position_targets"]
            for sample in batch
        ],

        dim=0
    )

    return output


def create_dataloaders_v3(
    batch_size=16,
    num_workers=2,
    augmentation="basic",
    seed=42
):

    train_dataset = LipSpeakDatasetV3(

        metadata_path=(
            "data/processed/v3/splits/"
            "train_encoded.csv"
        ),

        augmentation=augmentation
    )

    validation_dataset = LipSpeakDatasetV3(

        metadata_path=(
            "data/processed/v3/splits/"
            "validation_encoded.csv"
        ),

        augmentation="none"
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    common_options = {

        "batch_size": batch_size,

        "num_workers": num_workers,

        "collate_fn": multitask_collate_fn,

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

    print("\nV3 DATALOADER SUMMARY")

    print("Training samples:", len(train_dataset))

    print(
        "Validation samples:",
        len(validation_dataset)
    )

    print("Batch size:", batch_size)

    print("Workers:", num_workers)

    print("Training batches:", len(train_loader))

    print(
        "Validation batches:",
        len(validation_loader)
    )

    print("Test dataset: NOT LOADED")

    return train_loader, validation_loader


def main():

    train_loader, validation_loader = (
        create_dataloaders_v3(
            batch_size=16,
            num_workers=0
        )
    )

    batch = next(iter(train_loader))

    print("\nBATCH VALIDATION")

    for name, value in batch.items():

        if isinstance(value, torch.Tensor):

            print(
                name,
                tuple(value.shape),
                value.dtype
            )

    assert batch["videos"].shape == (
        16, 1, 75, 64, 128
    )

    assert batch["position_targets"].shape == (
        16, 6
    )

    assert batch["position_targets"].dtype == (
        torch.long
    )

    assert batch["input_lengths"].eq(75).all()

    assert not (
        {"s5", "s6"} & set(batch["speaker_ids"])
    )

    print("\nExample transcript:")

    print(batch["transcripts"][0])

    print("\nPosition targets:")

    print(batch["position_targets"][0])

    print("\nMulti-task DataLoader: PASSED")


if __name__ == "__main__":

    main()
