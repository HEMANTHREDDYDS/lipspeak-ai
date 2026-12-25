
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


HISTORY_PATH = Path(
    "reports/v2/training/training_history.csv"
)

FIGURE_DIR = Path(
    "reports/v2/figures"
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def plot_comparison(
    df,
    train_column,
    validation_column,
    title,
    ylabel,
    filename,
    percentage=False
):

    multiplier = 100 if percentage else 1

    best_index = df["val_cer"].idxmin()

    best_epoch = df.loc[
        best_index,
        "epoch"
    ]

    plt.figure(
        figsize=(12, 6)
    )

    plt.plot(

        df["epoch"],

        df[train_column] * multiplier,

        label="Training",

        marker="o",

        markersize=3
    )

    plt.plot(

        df["epoch"],

        df[validation_column] * multiplier,

        label="Validation",

        marker="o",

        markersize=3
    )

    plt.axvline(

        best_epoch,

        linestyle="--",

        color="gray",

        label=f"Best CER epoch: {best_epoch}"
    )

    plt.title(title)

    plt.xlabel("Epoch")

    plt.ylabel(ylabel)

    plt.legend()

    plt.grid(alpha=0.25)

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / filename,

        dpi=150
    )

    plt.close()


def main():

    df = pd.read_csv(
        HISTORY_PATH
    )

    plot_comparison(

        df,

        "train_loss",

        "val_loss",

        "LipSpeakNet V2 - CTC Loss",

        "Loss",

        "v2_training_loss.png"
    )

    plot_comparison(

        df,

        "train_cer",

        "val_cer",

        "LipSpeakNet V2 - Character Error Rate",

        "CER (%)",

        "v2_character_error_rate.png",

        percentage=True
    )

    plot_comparison(

        df,

        "train_wer",

        "val_wer",

        "LipSpeakNet V2 - Word Error Rate",

        "WER (%)",

        "v2_word_error_rate.png",

        percentage=True
    )

    plot_comparison(

        df,

        "train_accuracy",

        "val_accuracy",

        "LipSpeakNet V2 - Sentence Accuracy",

        "Exact sentence accuracy (%)",

        "v2_sentence_accuracy.png",

        percentage=True
    )

    plt.figure(
        figsize=(10, 5)
    )

    plt.plot(

        df["epoch"],

        df["learning_rate"],

        marker="o"
    )

    plt.title(
        "V2 Learning Rate Schedule"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Learning rate")

    plt.grid(alpha=0.25)

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / "v2_learning_rate.png",

        dpi=150
    )

    plt.close()

    plt.figure(
        figsize=(10, 5)
    )

    plt.bar(

        df["epoch"],

        df["epoch_seconds"] / 60
    )

    plt.title(
        "V2 Training Duration per Epoch"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Minutes")

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / "v2_training_duration.png",

        dpi=150
    )

    plt.close()

    print(
        "Training visualizations saved to:",
        FIGURE_DIR
    )


if __name__ == "__main__":

    main()
