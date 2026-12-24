
import json

import torch

from lipspeak.dataset_v2 import LipSpeakDatasetV2
from lipspeak.position_tokenizer import GRIDPositionTokenizer


class LipSpeakDatasetV3(LipSpeakDatasetV2):

    def __init__(
        self,
        metadata_path,
        augmentation="none"
    ):

        super().__init__(
            metadata_path=metadata_path,
            augmentation=augmentation
        )

        self.position_tokenizer = GRIDPositionTokenizer()

    def __getitem__(self, index):

        sample = super().__getitem__(index)

        # Generate position targets from the same
        # transcript used by the character tokenizer.

        labels = self.position_tokenizer.encode(
            sample["transcript"]
        )

        position_targets = torch.tensor(
            labels,
            dtype=torch.long
        )

        if position_targets.shape != (6,):

            raise RuntimeError(
                "Expected six position targets."
            )

        for index, num_classes in enumerate(
            self.position_tokenizer.num_classes
        ):

            label = position_targets[index].item()

            if not 0 <= label < num_classes:

                raise RuntimeError(
                    f"Invalid position target: {label}"
                )

        sample["position_targets"] = position_targets

        return sample
