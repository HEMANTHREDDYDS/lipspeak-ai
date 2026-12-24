
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset

from lipspeak.augmentations import VideoAugmentation


class LipSpeakDataset(Dataset):

    def __init__(
        self,
        metadata_path,
        augment=False
    ):

        self.metadata_path = Path(metadata_path)

        self.df = pd.read_csv(
            self.metadata_path
        )

        self.augment = augment

        self.augmentation = (
            VideoAugmentation()
            if augment
            else None
        )

        print(
            f"Loaded {self.metadata_path.name}: "
            f"{len(self.df)} samples"
        )

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        roi_path = Path(row["roi_path"])

        # Lazy loading
        with np.load(
            roi_path,
            allow_pickle=False
        ) as data:

            frames = data["frames"]

        if frames.shape != (75, 64, 128, 1):

            raise ValueError(
                f"Invalid tensor shape: {frames.shape}"
            )

        # NumPy to PyTorch
        video = torch.from_numpy(
            frames.copy()
        ).float()

        # (T, H, W, C) -> (C, T, H, W)
        video = video.permute(
            3, 0, 1, 2
        ).contiguous()

        # Scale to [0, 1]
        video = video / 255.0

        # Training-only augmentation
        if self.augmentation is not None:

            video = self.augmentation(video)

        # Normalize to [-1, 1]
        video = (video - 0.5) / 0.5

        # Load encoded transcript
        tokens = json.loads(
            row["token_ids"]
        )

        target = torch.tensor(
            tokens,
            dtype=torch.long
        )

        return {
            "video": video,
            "target": target,
            "input_length": video.shape[1],
            "target_length": len(tokens),
            "transcript": row["transcript"],
            "speaker_id": row["speaker_id"],
            "video_id": row["video_id"]
        }


def main():

    dataset = LipSpeakDataset(
        "data/processed/splits/train_encoded.csv",
        augment=True
    )

    sample = dataset[0]

    print("\n========== SAMPLE TEST ==========")

    print("Dataset size:", len(dataset))
    print("Video shape:", sample["video"].shape)
    print("Video dtype:", sample["video"].dtype)
    print("Minimum pixel:", sample["video"].min().item())
    print("Maximum pixel:", sample["video"].max().item())

    print("Target:", sample["target"])
    print("Input length:", sample["input_length"])
    print("Target length:", sample["target_length"])
    print("Transcript:", sample["transcript"])
    print("Speaker:", sample["speaker_id"])

    assert sample["video"].shape == (
        1, 75, 64, 128
    )

    assert sample["video"].dtype == torch.float32

    assert sample["video"].min() >= -1.0
    assert sample["video"].max() <= 1.0

    assert sample["target"].dtype == torch.long

    print("\nDataset tests: PASSED")


if __name__ == "__main__":

    main()
