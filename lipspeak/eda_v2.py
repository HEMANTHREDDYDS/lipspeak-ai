
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm

from lipspeak.grid_grammar import is_valid_sentence


# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = Path(
    "data/processed/v2/mouth_dataset.csv"
)

FAILURE_PATH = Path(
    "data/processed/v2/mouth_failures.csv"
)

V1_DATA_PATH = Path(
    "data/processed/mouth_dataset.csv"
)

REPORT_DIR = Path("reports/v2/eda")

FIGURE_DIR = Path("reports/v2/figures")

EXPECTED_SHAPE = (75, 64, 128, 1)

SEED = 42

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

sns.set_theme(style="whitegrid")


# ==========================================
# SAVE FIGURES
# ==========================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


def sort_speakers(speakers):

    return sorted(
        speakers,
        key=lambda speaker: int(speaker[1:])
    )


# ==========================================
# SPEAKER DISTRIBUTION
# ==========================================

def analyse_speakers(df, failed):

    counts = df.groupby("speaker_id").size()

    counts = counts.reindex(
        sort_speakers(counts.index)
    )

    failure_counts = (
        failed.groupby("speaker_id")
        .size()
        .reindex(counts.index, fill_value=0)
    )

    distribution = pd.DataFrame({

        "speaker_id": counts.index,

        "successful": counts.values,

        "failed": failure_counts.values

    })

    distribution["total"] = (
        distribution["successful"]
        + distribution["failed"]
    )

    distribution["success_rate"] = (
        distribution["successful"]
        / distribution["total"]
    )

    distribution.to_csv(
        REPORT_DIR / "speaker_distribution.csv",
        index=False
    )

    plt.figure(figsize=(16, 6))

    plt.bar(
        counts.index,
        counts.values,
        label="Successful",
        color="steelblue"
    )

    plt.bar(
        counts.index,
        failure_counts.values,
        bottom=counts.values,
        label="Failed",
        color="indianred"
    )

    plt.title(
        "LipSpeak AI V2 - Speaker Distribution"
    )

    plt.xlabel("Speaker")

    plt.ylabel("Videos")

    plt.xticks(rotation=45)

    plt.legend()

    save_figure("eda_speaker_distribution.png")

    plt.figure(figsize=(14, 5))

    plt.bar(
        distribution["speaker_id"],
        distribution["success_rate"] * 100,
        color="seagreen"
    )

    plt.ylim(95, 100.5)

    plt.title(
        "Extraction Success Rate by Speaker"
    )

    plt.ylabel("Success rate (%)")

    plt.xticks(rotation=45)

    save_figure("eda_speaker_success_rate.png")

    return distribution


# ==========================================
# VIDEO METADATA ANALYSIS
# ==========================================

def analyse_video_metadata(df):

    columns = [
        ("duration", "Duration (seconds)"),
        ("frame_count", "Original frame count"),
        ("fps", "Frames per second")
    ]

    for column, label in columns:

        plt.figure(figsize=(10, 5))

        plt.hist(
            df[column],
            bins=30,
            color="steelblue",
            edgecolor="white"
        )

        plt.title(f"Distribution of {label}")

        plt.xlabel(label)

        plt.ylabel("Number of videos")

        save_figure(f"eda_{column}.png")

    df[
        [
            "duration",
            "frame_count",
            "fps",
            "width",
            "height",
            "detection_rate"
        ]
    ].describe().to_csv(
        REPORT_DIR / "video_statistics.csv"
    )


# ==========================================
# VOCABULARY ANALYSIS
# ==========================================

def analyse_vocabulary(df):

    words = Counter()

    characters = Counter()

    for transcript in df["transcript"]:

        words.update(transcript.split())

        characters.update(transcript)

    word_df = pd.DataFrame(
        words.most_common(),
        columns=["word", "frequency"]
    )

    character_df = pd.DataFrame(
        characters.most_common(),
        columns=["character", "frequency"]
    )

    word_df.to_csv(
        REPORT_DIR / "vocabulary.csv",
        index=False
    )

    character_df.to_csv(
        REPORT_DIR / "character_frequency.csv",
        index=False
    )

    top_words = word_df.head(30)

    plt.figure(figsize=(12, 9))

    sns.barplot(
        data=top_words,
        x="frequency",
        y="word",
        color="steelblue"
    )

    plt.title("Top 30 Most Frequent Words")

    save_figure("eda_word_frequency.png")

    plot_characters = character_df.copy()

    plot_characters["character"] = (
        plot_characters["character"]
        .replace({" ": "SPACE"})
    )

    plt.figure(figsize=(15, 5))

    sns.barplot(
        data=plot_characters,
        x="character",
        y="frequency",
        color="seagreen"
    )

    plt.title("Character Frequency Distribution")

    plt.xticks(rotation=45)

    save_figure("eda_character_frequency.png")

    lengths = df["transcript"].str.len()

    plt.figure(figsize=(10, 5))

    plt.hist(
        lengths,
        bins=range(
            int(lengths.min()),
            int(lengths.max()) + 2
        ),
        color="mediumpurple",
        edgecolor="white"
    )

    plt.title("Transcript Character Length")

    plt.xlabel("Number of characters")

    plt.ylabel("Videos")

    save_figure("eda_transcript_length.png")

    return words, characters


# ==========================================
# GRID SENTENCE STRUCTURE
# ==========================================

def analyse_sentence_structure(df):

    positions = [
        "command",
        "colour",
        "preposition",
        "letter",
        "digit",
        "adverb"
    ]

    tokens = pd.DataFrame(
        df["transcript"].str.split().tolist(),
        columns=positions
    )

    fig, axes = plt.subplots(
        3, 2,
        figsize=(17, 15)
    )

    records = []

    for ax, position in zip(
        axes.flat,
        positions
    ):

        counts = tokens[position].value_counts()

        counts.plot(
            kind="bar",
            ax=ax,
            color="steelblue"
        )

        ax.set_title(position.capitalize())

        ax.set_ylabel("Frequency")

        ax.tick_params(
            axis="x",
            rotation=45
        )

        for token, frequency in counts.items():

            records.append({

                "position": position,

                "token": token,

                "frequency": int(frequency)

            })

    fig.suptitle(
        "GRID Sentence Structure Analysis",
        fontsize=18
    )

    save_figure("eda_grid_sentence_structure.png")

    pd.DataFrame(records).to_csv(
        REPORT_DIR / "grid_token_distribution.csv",
        index=False
    )


# ==========================================
# LANDMARK QUALITY ANALYSIS
# ==========================================

def analyse_detection_quality(df):

    quality = df.groupby("speaker_id")[
        "detection_rate"
    ].agg([
        "count",
        "mean",
        "min",
        "max",
        "std"
    ])

    quality = quality.reindex(
        sort_speakers(quality.index)
    )

    quality.to_csv(
        REPORT_DIR / "detection_by_speaker.csv"
    )

    plt.figure(figsize=(15, 6))

    plt.bar(
        quality.index,
        quality["mean"] * 100,
        color="seagreen"
    )

    plt.ylim(80, 100.5)

    plt.title(
        "Average Landmark Detection by Speaker"
    )

    plt.ylabel("Detection rate (%)")

    plt.xticks(rotation=45)

    save_figure("eda_detection_by_speaker.png")

    plt.figure(figsize=(10, 5))

    plt.hist(
        df["detection_rate"] * 100,
        bins=30,
        color="steelblue",
        edgecolor="white"
    )

    plt.yscale("log")

    plt.title(
        "Landmark Detection Rate Distribution"
    )

    plt.xlabel("Detection rate (%)")

    plt.ylabel("Videos (log scale)")

    save_figure("eda_detection_distribution.png")

    low_quality = df[
        df["detection_rate"] < 0.95
    ].sort_values("detection_rate")

    low_quality.to_csv(
        REPORT_DIR / "low_detection_samples.csv",
        index=False
    )

    return low_quality


# ==========================================
# COMPLETE TENSOR INTEGRITY CHECK
# ==========================================

def validate_all_tensors(df):

    failures = []

    for row in tqdm(
        df.itertuples(index=False),
        total=len(df),
        desc="Validating all mouth tensors"
    ):

        try:

            path = Path(row.roi_path)

            if not path.exists():

                raise FileNotFoundError(
                    str(path)
                )

            with np.load(
                path,
                allow_pickle=False
            ) as data:

                frames = data["frames"]

                rate = float(
                    data["detection_rate"]
                )

                if frames.shape != EXPECTED_SHAPE:

                    raise ValueError(
                        f"Incorrect shape: {frames.shape}"
                    )

                if frames.dtype != np.uint8:

                    raise ValueError(
                        f"Incorrect dtype: {frames.dtype}"
                    )

                if not np.isfinite(rate):

                    raise ValueError(
                        "Non-finite detection rate"
                    )

                if not 0.80 <= rate <= 1.0:

                    raise ValueError(
                        "Detection rate outside valid range"
                    )

                if not np.isclose(
                    rate,
                    row.detection_rate
                ):

                    raise ValueError(
                        "Detection rate metadata mismatch"
                    )

                if frames.min() == frames.max():

                    raise ValueError(
                        "Constant pixel tensor"
                    )

        except Exception as error:

            failures.append({

                "speaker_id": row.speaker_id,

                "video_id": row.video_id,

                "roi_path": row.roi_path,

                "error": str(error)

            })

    invalid = pd.DataFrame(
        failures,
        columns=[
            "speaker_id",
            "video_id",
            "roi_path",
            "error"
        ]
    )

    invalid.to_csv(
        REPORT_DIR / "invalid_tensors.csv",
        index=False
    )

    return invalid


# ==========================================
# PIXEL DISTRIBUTION
# ==========================================

def analyse_pixels(df):

    rng = np.random.default_rng(SEED)

    samples = df.sample(
        min(200, len(df)),
        random_state=SEED
    )

    pixels = []

    for row in samples.itertuples(index=False):

        with np.load(
            row.roi_path,
            allow_pickle=False
        ) as data:

            frames = data["frames"].reshape(-1)

            selected = rng.choice(
                frames,
                size=min(5000, len(frames)),
                replace=False
            )

            pixels.append(selected)

    pixels = np.concatenate(pixels)

    plt.figure(figsize=(10, 5))

    plt.hist(
        pixels,
        bins=64,
        range=(0, 256),
        color="slateblue"
    )

    plt.title("Mouth ROI Pixel Intensity")

    plt.xlabel("Pixel intensity")

    plt.ylabel("Frequency")

    save_figure("eda_pixel_distribution.png")

    statistics = {

        "sampled_videos": len(samples),

        "sampled_pixels": len(pixels),

        "mean": float(pixels.mean()),

        "std": float(pixels.std()),

        "minimum": int(pixels.min()),

        "maximum": int(pixels.max())

    }

    with open(
        REPORT_DIR / "pixel_statistics.json",
        "w"
    ) as file:

        json.dump(
            statistics,
            file,
            indent=4
        )

    return statistics


# ==========================================
# FAILURE ANALYSIS
# ==========================================

def analyse_failures(failed):

    failed["error"].value_counts().rename(
        "count"
    ).to_csv(
        REPORT_DIR / "failure_reasons.csv"
    )

    counts = failed.groupby(
        "speaker_id"
    ).size().sort_values(
        ascending=False
    )

    plt.figure(figsize=(9, 5))

    counts.plot(
        kind="bar",
        color="indianred"
    )

    plt.title("Mouth Extraction Failures")

    plt.ylabel("Failed videos")

    plt.xticks(rotation=0)

    save_figure("eda_extraction_failures.png")


# ==========================================
# V1 VS V2 COMPARISON
# ==========================================

def compare_versions(df):

    v1 = pd.read_csv(V1_DATA_PATH)

    comparison = pd.DataFrame([

        {
            "version": "V1",
            "samples": len(v1),
            "speakers": v1["speaker_id"].nunique(),
            "average_detection_rate":
                v1["detection_rate"].mean()
        },

        {
            "version": "V2",
            "samples": len(df),
            "speakers": df["speaker_id"].nunique(),
            "average_detection_rate":
                df["detection_rate"].mean()
        }

    ])

    comparison.to_csv(
        REPORT_DIR / "version_comparison.csv",
        index=False
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    axes[0].bar(
        comparison["version"],
        comparison["samples"],
        color=["slategray", "seagreen"]
    )

    axes[0].set_title("Dataset Size")

    axes[0].set_ylabel("Successful samples")

    axes[1].bar(
        comparison["version"],
        comparison["speakers"],
        color=["slategray", "steelblue"]
    )

    axes[1].set_title("Speaker Diversity")

    axes[1].set_ylabel("Speakers")

    save_figure("eda_version_comparison.png")

    return comparison


# ==========================================
# MAIN EDA PIPELINE
# ==========================================

def main():

    print("\n====================================")

    print("LIPSPEAK AI V2 - DATASET ANALYSIS")

    print("====================================")

    df = pd.read_csv(DATA_PATH)

    failed = pd.read_csv(FAILURE_PATH)

    print("\nDataset shape:", df.shape)

    print("Successful samples:", len(df))

    print("Failed samples:", len(failed))

    print("Speakers:", df["speaker_id"].nunique())

    print("\nDataset columns:")

    print(df.columns.tolist())

    # Empty validation_errors is expected
    # for successfully validated videos.

    required_columns = [
        "speaker_id",
        "video_id",
        "transcript",
        "roi_path",
        "detection_rate",
        "roi_frames",
        "roi_height",
        "roi_width"
    ]

    missing_values = int(
        df[required_columns].isna().sum().sum()
    )

    duplicates = int(
        df.duplicated(
            ["speaker_id", "video_id"]
        ).sum()
    )

    invalid_grammar = int(
        (~df["transcript"].apply(
            is_valid_sentence
        )).sum()
    )

    print("\nMissing required values:", missing_values)

    print("Duplicate samples:", duplicates)

    print("Invalid GRID transcripts:", invalid_grammar)

    if missing_values or duplicates or invalid_grammar:

        raise RuntimeError(
            "Metadata integrity checks failed."
        )

    print("\n1. Analysing speakers...")

    distribution = analyse_speakers(
        df,
        failed
    )

    print("2. Analysing video metadata...")

    analyse_video_metadata(df)

    print("3. Analysing vocabulary...")

    words, characters = analyse_vocabulary(df)

    print("4. Analysing GRID sentence structure...")

    analyse_sentence_structure(df)

    print("5. Analysing landmark quality...")

    low_quality = analyse_detection_quality(df)

    print("6. Validating all tensors...")

    invalid_tensors = validate_all_tensors(df)

    if not invalid_tensors.empty:

        raise RuntimeError(
            "Invalid tensors detected. "
            "Review invalid_tensors.csv."
        )

    print("7. Analysing pixel intensity...")

    pixel_stats = analyse_pixels(df)

    print("8. Analysing extraction failures...")

    analyse_failures(failed)

    print("9. Comparing V1 and V2...")

    comparison = compare_versions(df)

    lengths = df["transcript"].str.len()

    # ======================================
    # FINAL SUMMARY
    # ======================================

    summary = {

        "dataset_version": "v2",

        "total_samples": len(df),

        "failed_extractions": len(failed),

        "total_speakers": int(
            df["speaker_id"].nunique()
        ),

        "unique_words": len(words),

        "unique_characters": len(characters),

        "missing_required_values": missing_values,

        "duplicate_samples": duplicates,

        "invalid_grammar": invalid_grammar,

        "invalid_tensors": len(invalid_tensors),

        "average_duration_seconds": float(
            df["duration"].mean()
        ),

        "average_detection_rate": float(
            df["detection_rate"].mean()
        ),

        "minimum_detection_rate": float(
            df["detection_rate"].min()
        ),

        "samples_below_95_percent_detection":
            len(low_quality),

        "minimum_transcript_length": int(
            lengths.min()
        ),

        "maximum_transcript_length": int(
            lengths.max()
        ),

        "average_transcript_length": float(
            lengths.mean()
        ),

        "tensor_shape": list(EXPECTED_SHAPE),

        "tensor_dtype": "uint8",

        "pixel_statistics": pixel_stats,

        "speaker_distribution": {

            str(row.speaker_id): int(row.successful)

            for row in distribution.itertuples(
                index=False
            )

        },

        "eda_passed": (
            missing_values == 0
            and duplicates == 0
            and invalid_grammar == 0
            and len(invalid_tensors) == 0
            and len(df) + len(failed) == 22000
            and df["speaker_id"].nunique() == 22
        )

    }

    with open(
        REPORT_DIR / "dataset_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n========== V1 VS V2 ==========")

    print(comparison.to_string(index=False))

    print("\n========== EDA SUMMARY ==========")

    print(json.dumps(summary, indent=4))

    print("\nReports:", REPORT_DIR)

    print("Figures:", FIGURE_DIR)

    print("\nEDA completed.")


if __name__ == "__main__":

    main()
