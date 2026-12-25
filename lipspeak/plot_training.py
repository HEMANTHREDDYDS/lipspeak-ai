
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


sns.set_theme(style="whitegrid")

OUTPUT = Path("reports/figures")

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

df = pd.read_csv(
    "reports/training/training_history.csv"
)


def plot_metric(
    train_column,
    val_column,
    title,
    ylabel,
    filename,
    percentage=False
):

    multiplier = 100 if percentage else 1

    plt.figure(figsize=(11, 6))

    plt.plot(
        df["epoch"],
        df[train_column] * multiplier,
        marker="o",
        label="Training",
        linewidth=2
    )

    plt.plot(
        df["epoch"],
        df[val_column] * multiplier,
        marker="o",
        label="Validation",
        linewidth=2
    )

    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {filename}")


# 1. CTC Loss

plot_metric(
    "train_loss",
    "val_loss",
    "LipSpeak AI - Training and Validation Loss",
    "CTC Loss",
    "training_loss.png"
)


# 2. Character Error Rate

plot_metric(
    "train_cer",
    "val_cer",
    "LipSpeak AI - Character Error Rate",
    "CER (%)",
    "character_error_rate.png",
    percentage=True
)


# 3. Word Error Rate

plot_metric(
    "train_wer",
    "val_wer",
    "LipSpeak AI - Word Error Rate",
    "WER (%)",
    "word_error_rate.png",
    percentage=True
)


# 4. Sentence Accuracy

plot_metric(
    "train_accuracy",
    "val_accuracy",
    "LipSpeak AI - Sentence Accuracy",
    "Accuracy (%)",
    "sentence_accuracy.png",
    percentage=True
)


# 5. Learning Rate

plt.figure(figsize=(10, 5))

plt.plot(
    df["epoch"],
    df["learning_rate"],
    marker="o",
    linewidth=2
)

plt.yscale("log")
plt.title("LipSpeak AI - Learning Rate Schedule")
plt.xlabel("Epoch")
plt.ylabel("Learning Rate")
plt.tight_layout()

plt.savefig(
    OUTPUT / "learning_rate.png",
    dpi=150
)

plt.close()


# 6. Training Duration

plt.figure(figsize=(10, 5))

plt.bar(
    df["epoch"],
    df["epoch_seconds"] / 60
)

plt.xlabel("Epoch")
plt.ylabel("Duration (Minutes)")
plt.title("LipSpeak AI - Training Duration")
plt.tight_layout()

plt.savefig(
    OUTPUT / "training_duration.png",
    dpi=150
)

plt.close()


# Best Model Summary

best = df.loc[df["val_cer"].idxmin()]

print("\n========== BEST EPOCH ==========")

print(best.to_string())

print("\n========== SUMMARY ==========")

print("Completed epochs:", len(df))

print(
    "Best validation CER:",
    f"{best['val_cer']:.2%}"
)

print(
    "Total epoch runtime:",
    f"{df['epoch_seconds'].sum() / 60:.2f} minutes"
)

print("\nAll training visualizations saved successfully.")
