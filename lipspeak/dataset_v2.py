
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset

from lipspeak.augmentations import VideoAugmentation

from lipspeak.augmentations_v2 import (
    AdvancedVideoAugmentation
)


class LipSpeakDatasetV2(Dataset):

    def __init__(
        self,
        metadata_path,
        augmentation="none"
    ):

        self.metadata_path = Path(
            metadata_path
        )

        self.df = pd.read_csv(
            self.metadata_path
        )

        self.augmentation_mode = augmentation

        if augmentation == "basic":

            self.transform = VideoAugmentation()

        elif augmentation == "advanced":

            self.transform = (
                AdvancedVideoAugmentation()
            )

        elif augmentation == "none":

            self.transform = None

        else:

            raise ValueError(
                f"Unknown augmentation: {augmentation}"
            )

        print(
            f"Loaded {self.metadata_path.name}: "
            f"{len(self.df)} samples | "
            f"augmentation={augmentation}"
        )

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        roi_path = Path(
            row["roi_path"]
        )

        # Load individual tensors lazily.

        with np.load(
            roi_path,
            allow_pickle=False
        ) as data:

            frames = data["frames"]

        if frames.shape != (
            75, 64, 128, 1
        ):

            raise ValueError(
                f"Invalid tensor: {roi_path}"
            )

        if frames.dtype != np.uint8:

            raise ValueError(
                f"Invalid tensor dtype: {roi_path}"
            )

        # Convert THWC into CTHW.

        video = torch.from_numpy(
            frames.copy()
        ).float()

        video = video.permute(
            3, 0, 1, 2
        ).contiguous()

        # Normalize to [0, 1].

        video = video / 255.0

        # Training augmentation.

        if self.transform is not None:

            video = self.transform(video)

        # Normalize to [-1, 1].

        video = (
            video - 0.5
        ) / 0.5

        tokens = json.loads(
            row["token_ids"]
        )

        target = torch.tensor(
            tokens,
            dtype=torch.long
        )

        if len(tokens) != int(
            row["target_length"]
        ):

            raise ValueError(
                "Target length mismatch"
            )

        if video.shape != (
            1, 75, 64, 128
        ):

            raise ValueError(
                "Augmentation changed tensor shape"
            )

        return {

            "video": video.contiguous(),

            "target": target,

            "input_length": video.shape[1],

            "target_length": len(tokens),

            "transcript": row["transcript"],

            "speaker_id": row["speaker_id"],

            "video_id": row["video_id"]

        }


if __name__ == "__main__":

    dataset = LipSpeakDatasetV2(

        "data/processed/v2/splits/train_encoded.csv",

        augmentation="advanced"
    )

    sample = dataset[0]

    print("\nVideo shape:", sample["video"].shape)

    print("Video dtype:", sample["video"].dtype)

    print("Minimum:", sample["video"].min().item())

    print("Maximum:", sample["video"].max().item())

    print("Target:", sample["target"])

    print("Transcript:", sample["transcript"])

    print("Input length:", sample["input_length"])

    print("Target length:", sample["target_length"])
