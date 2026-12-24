
import random
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from lipspeak.dataset_v2 import LipSpeakDatasetV2


def main():

    random.seed(42)

    np.random.seed(42)

    torch.manual_seed(42)

    path = (
        "data/processed/v2/splits/train_encoded.csv"
    )

    modes = [
        "none",
        "basic",
        "advanced"
    ]

    datasets = [

        LipSpeakDatasetV2(
            path,
            augmentation=mode
        )

        for mode in modes

    ]

    sample_index = 100

    samples = [

        dataset[sample_index]

        for dataset in datasets

    ]

    indices = [
        0, 12, 24, 36, 48, 60, 74
    ]

    fig, axes = plt.subplots(

        3, 7,

        figsize=(18, 8)

    )

    for row_index, sample in enumerate(samples):

        video = (
            sample["video"] + 1
        ) / 2

        for col_index, frame_index in enumerate(indices):

            ax = axes[
                row_index,
                col_index
            ]

            ax.imshow(

                video[
                    0,
                    frame_index
                ].numpy(),

                cmap="gray",

                vmin=0,

                vmax=1
            )

            ax.set_xticks([])

            ax.set_yticks([])

            if row_index == 0:

                ax.set_title(
                    f"Frame {frame_index + 1}"
                )

            if col_index == 0:

                ax.set_ylabel(
                    modes[row_index].upper()
                )

    fig.suptitle(

        "LipSpeak AI V2 - Video Augmentation\n"

        f"Transcript: {samples[0]['transcript']}",

        fontsize=16
    )

    plt.tight_layout()

    output = Path(

        "reports/v2/figures/"
        "augmentation_comparison.png"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.savefig(
        output,
        dpi=150
    )

    plt.close()

    print(
        "Visualization saved:",
        output
    )


if __name__ == "__main__":

    main()
