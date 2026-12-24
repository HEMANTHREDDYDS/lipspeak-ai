
from pathlib import Path
from collections import Counter
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm


DATA_PATH = Path(
    "data/processed/mouth_dataset.csv"
)

REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")
print("Dataset shape:", df.shape)
print("Total samples:", len(df))
print("Total speakers:", df["speaker_id"].nunique())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate speaker-video pairs:")
print(
    df.duplicated(
        subset=["speaker_id", "video_id"]
    ).sum()
)


def save_figure(name):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / name,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


# 1. Speaker distribution

speaker_counts = (
    df["speaker_id"]
    .value_counts()
    .sort_index()
)

plt.figure(figsize=(10, 5))

sns.barplot(
    x=speaker_counts.index,
    y=speaker_counts.values
)

plt.title("Videos per Speaker")
plt.xlabel("Speaker")
plt.ylabel("Number of Videos")

save_figure("speaker_distribution.png")


# 2. Video duration

plt.figure(figsize=(10, 5))

sns.histplot(
    df["duration"],
    bins=20
)

plt.title("Original Video Duration")
plt.xlabel("Duration (seconds)")

save_figure("video_duration.png")


# 3. Original frame distribution

plt.figure(figsize=(10, 5))

sns.histplot(
    df["frame_count"],
    bins=20
)

plt.title("Original Video Frame Distribution")
plt.xlabel("Frame Count")

save_figure("frame_distribution.png")


# 4. Vocabulary analysis

words = Counter(
    word
    for transcript in df["transcript"]
    for word in transcript.split()
)

word_df = pd.DataFrame(
    words.most_common(),
    columns=["word", "frequency"]
)

word_df.to_csv(
    REPORT_DIR / "vocabulary.csv",
    index=False
)

plt.figure(figsize=(12, 7))

sns.barplot(
    data=word_df.head(25),
    x="frequency",
    y="word"
)

plt.title("Top 25 Most Frequent Words")

save_figure("word_frequency.png")


# 5. Character frequency

characters = Counter(
    character
    for transcript in df["transcript"]
    for character in transcript
)

character_df = pd.DataFrame(
    characters.most_common(),
    columns=["character", "frequency"]
)

character_df.to_csv(
    REPORT_DIR / "character_frequency.csv",
    index=False
)

plot_chars = character_df.copy()

plot_chars["character"] = (
    plot_chars["character"]
    .replace(" ", "SPACE")
)

plt.figure(figsize=(14, 5))

sns.barplot(
    data=plot_chars,
    x="character",
    y="frequency"
)

plt.title("Character Frequency")

save_figure("character_frequency.png")


# 6. Transcript length

df["character_count"] = (
    df["transcript"].str.len()
)

plt.figure(figsize=(10, 5))

sns.histplot(
    df["character_count"],
    bins=20
)

plt.title("Transcript Character Length")

save_figure("transcript_length.png")


# 7. Facial landmark detection quality

plt.figure(figsize=(10, 5))

sns.histplot(
    df["detection_rate"] * 100,
    bins=20
)

plt.title("Facial Landmark Detection Rate")
plt.xlabel("Detection Rate (%)")

save_figure("landmark_detection_rate.png")


# 8. Detection quality by speaker

plt.figure(figsize=(10, 5))

sns.boxplot(
    data=df,
    x="speaker_id",
    y="detection_rate"
)

plt.title("Detection Quality by Speaker")

save_figure("detection_by_speaker.png")


# 9. Pixel distribution

rng = np.random.default_rng(42)

sample_df = df.sample(
    min(100, len(df)),
    random_state=42
)

pixels = []

for row in sample_df.itertuples():

    with np.load(row.roi_path) as data:

        frames = data["frames"]

        sampled_pixels = rng.choice(
            frames.ravel(),
            size=5000,
            replace=False
        )

        pixels.append(sampled_pixels)

pixels = np.concatenate(pixels)

plt.figure(figsize=(10, 5))

sns.histplot(
    pixels,
    bins=50
)

plt.title("Sampled Pixel Intensity Distribution")
plt.xlabel("Pixel Intensity")

save_figure("pixel_distribution.png")


# 10. Full tensor integrity check

print("\n========== TENSOR INTEGRITY ==========")

invalid_tensors = []

for row in tqdm(
    df.itertuples(),
    total=len(df),
    desc="Checking tensors"
):

    try:

        with np.load(row.roi_path) as data:

            frames = data["frames"]

            if frames.shape != (75, 64, 128, 1):

                raise ValueError(
                    f"Invalid shape: {frames.shape}"
                )

            if frames.dtype != np.uint8:

                raise ValueError(
                    f"Invalid dtype: {frames.dtype}"
                )

            if frames.min() == frames.max():

                raise ValueError(
                    "Constant pixel tensor"
                )

    except Exception as error:

        invalid_tensors.append({
            "speaker_id": row.speaker_id,
            "video_id": row.video_id,
            "roi_path": row.roi_path,
            "error": str(error)
        })


invalid_df = pd.DataFrame(
    invalid_tensors,
    columns=[
        "speaker_id",
        "video_id",
        "roi_path",
        "error"
    ]
)

invalid_df.to_csv(
    REPORT_DIR / "invalid_tensors.csv",
    index=False
)


# 11. Generate dataset summary

summary = {
    "total_samples": int(len(df)),
    "total_speakers": int(
        df["speaker_id"].nunique()
    ),
    "unique_words": len(words),
    "unique_characters": len(characters),
    "average_duration": float(
        df["duration"].mean()
    ),
    "average_detection_rate": float(
        df["detection_rate"].mean()
    ),
    "minimum_detection_rate": float(
        df["detection_rate"].min()
    ),
    "invalid_tensors": len(invalid_tensors),
    "tensor_shape": [75, 64, 128, 1],
    "tensor_dtype": "uint8",
    "speaker_distribution": {
        str(k): int(v)
        for k, v in speaker_counts.items()
    }
}

with open(
    REPORT_DIR / "dataset_summary.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)

print("\n========== FINAL EDA SUMMARY ==========")

print(json.dumps(summary, indent=4))

print("\nEDA completed successfully!")
print("Figures saved to:", FIGURE_DIR)
