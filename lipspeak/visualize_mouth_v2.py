
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


METADATA_PATH = Path(
    "data/processed/v2/pilot_mouth_dataset.csv"
)

OUTPUT_DIR = Path(
    "reports/v2/figures"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def main():

    df = pd.read_csv(
        METADATA_PATH
    )

    if df.empty:

        raise RuntimeError(
            "No successful pilot samples."
        )

    sample = df.sample(
        1,
        random_state=42
    ).iloc[0]

    with np.load(
        sample["roi_path"],
        allow_pickle=False
    ) as data:

        frames = data["frames"]

        detection_rate = float(
            data["detection_rate"]
        )

    indices = np.linspace(
        0,
        len(frames) - 1,
        15
    ).astype(int)

    fig, axes = plt.subplots(
        3,
        5,
        figsize=(15, 7)
    )

    for ax, index in zip(
        axes.flat,
        indices
    ):

        ax.imshow(
            frames[index, :, :, 0],
            cmap="gray",
            vmin=0,
            vmax=255
        )

        ax.set_title(
            f"Frame {index + 1}"
        )

        ax.axis("off")

    fig.suptitle(

        f"LipSpeak AI V2 - {sample['speaker_id']}\n"

        f"Transcript: {sample['transcript']}\n"

        f"Detection rate: {detection_rate:.2%}",

        fontsize=15
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "pilot_mouth_extraction.png"
    )

    plt.savefig(
        output_path,
        dpi=150
    )

    plt.close()

    print(
        "Speaker:",
        sample["speaker_id"]
    )

    print(
        "Transcript:",
        sample["transcript"]
    )

    print(
        "Tensor shape:",
        frames.shape
    )

    print(
        "Data type:",
        frames.dtype
    )

    print(
        "Detection rate:",
        f"{detection_rate:.2%}"
    )

    print(
        "Minimum pixel:",
        frames.min()
    )

    print(
        "Maximum pixel:",
        frames.max()
    )

    print(
        "Figure saved to:",
        output_path
    )


if __name__ == "__main__":

    main()
