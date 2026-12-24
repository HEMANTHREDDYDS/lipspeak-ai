
from pathlib import Path

import matplotlib.pyplot as plt

from lipspeak.dataset import LipSpeakDataset


def main():

    original_dataset = LipSpeakDataset(
        "data/processed/splits/train_encoded.csv",
        augment=False
    )

    augmented_dataset = LipSpeakDataset(
        "data/processed/splits/train_encoded.csv",
        augment=True
    )

    original = original_dataset[0]
    augmented = augmented_dataset[0]

    original_video = (
        original["video"] * 0.5 + 0.5
    )

    augmented_video = (
        augmented["video"] * 0.5 + 0.5
    )

    frame_indices = [0, 12, 24, 36, 48, 60, 74]

    fig, axes = plt.subplots(
        2,
        len(frame_indices),
        figsize=(16, 5)
    )

    for col, frame_idx in enumerate(frame_indices):

        axes[0, col].imshow(
            original_video[0, frame_idx].numpy(),
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[0, col].set_title(
            f"Frame {frame_idx}"
        )

        axes[1, col].imshow(
            augmented_video[0, frame_idx].numpy(),
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[0, col].axis("off")
        axes[1, col].axis("off")

    fig.text(
        0.01, 0.68,
        "Original",
        rotation=90
    )

    fig.text(
        0.01, 0.25,
        "Augmented",
        rotation=90
    )

    fig.suptitle(
        f"Transcript: {original['transcript']}"
    )

    plt.tight_layout(
        rect=[0.03, 0, 1, 0.94]
    )

    output = Path(
        "reports/figures/video_augmentation.png"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.savefig(
        output,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("Augmentation visualization saved:", output)


if __name__ == "__main__":

    main()
