
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = Path(
    "data/processed/v2/mouth_dataset.csv"
)

EDA_PATH = Path(
    "reports/v2/eda/dataset_summary.json"
)

OUTPUT_DIR = Path(
    "data/processed/v2/splits"
)

REPORT_DIR = Path(
    "reports/v2/splits"
)

FIGURE_DIR = Path(
    "reports/v2/figures"
)

SEED = 42

EXPECTED_SAMPLES = 21980

TRAIN_SPEAKERS = {
    "s1", "s2", "s3", "s4",
    "s7", "s8", "s9", "s10",
    "s11", "s12", "s13", "s14",
    "s15", "s16", "s17", "s18",
    "s19", "s20", "s22", "s23"
}

VALIDATION_SPEAKERS = {"s5"}

TEST_SPEAKERS = {"s6"}

OUTPUT_DIR.mkdir(
    parents=True, exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True, exist_ok=True
)

FIGURE_DIR.mkdir(
    parents=True, exist_ok=True
)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def sort_speakers(speakers):

    return sorted(
        speakers,
        key=lambda value: int(value[1:])
    )


def sample_keys(df):

    return set(
        zip(
            df["speaker_id"],
            df["video_id"]
        )
    )


# ==========================================
# VERIFY EDA STATUS
# ==========================================

def verify_eda():

    with open(EDA_PATH) as file:

        summary = json.load(file)

    if not summary["eda_passed"]:

        raise RuntimeError(
            "EDA checks have not passed."
        )

    if summary["invalid_tensors"] != 0:

        raise RuntimeError(
            "Invalid tensors detected."
        )


# ==========================================
# VERIFY SPEAKER SEPARATION
# ==========================================

def verify_speaker_groups():

    groups = [
        TRAIN_SPEAKERS,
        VALIDATION_SPEAKERS,
        TEST_SPEAKERS
    ]

    for i in range(len(groups)):

        for j in range(i + 1, len(groups)):

            overlap = groups[i] & groups[j]

            if overlap:

                raise RuntimeError(
                    f"Speaker leakage: {overlap}"
                )


# ==========================================
# VERIFY V1 EVALUATION CONSISTENCY
# ==========================================

def verify_v1_evaluation_split(
    current_df,
    split_name
):

    previous_path = Path(
        f"data/processed/splits/{split_name}.csv"
    )

    previous_df = pd.read_csv(previous_path)

    columns = [
        "speaker_id",
        "video_id",
        "transcript"
    ]

    previous = previous_df[
        columns
    ].sort_values(
        ["speaker_id", "video_id"]
    ).reset_index(drop=True)

    current = current_df[
        columns
    ].sort_values(
        ["speaker_id", "video_id"]
    ).reset_index(drop=True)

    if not previous.equals(current):

        raise RuntimeError(
            f"V1 and V2 {split_name} "
            "datasets are inconsistent."
        )

    print(
        f"V1/V2 {split_name} consistency: PASS"
    )


# ==========================================
# MAIN PIPELINE
# ==========================================

def main():

    print("\n====================================")

    print("LIPSPEAK AI V2 - DATASET SPLITTING")

    print("====================================")

    verify_eda()

    verify_speaker_groups()

    df = pd.read_csv(DATA_PATH)

    if len(df) != EXPECTED_SAMPLES:

        raise RuntimeError(
            f"Expected {EXPECTED_SAMPLES} samples, "
            f"found {len(df)}."
        )

    if df.duplicated(
        ["speaker_id", "video_id"]
    ).any():

        raise RuntimeError(
            "Duplicate dataset samples."
        )

    expected_speakers = (
        TRAIN_SPEAKERS
        | VALIDATION_SPEAKERS
        | TEST_SPEAKERS
    )

    actual_speakers = set(
        df["speaker_id"]
    )

    if actual_speakers != expected_speakers:

        raise RuntimeError(
            "Unexpected speaker distribution."
        )

    # --------------------------------------
    # CREATE TRAINING DATASET
    # --------------------------------------

    train_df = df[
        df["speaker_id"].isin(
            TRAIN_SPEAKERS
        )
    ].sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    # --------------------------------------
    # CREATE VALIDATION DATASET
    # --------------------------------------

    validation_df = df[
        df["speaker_id"].isin(
            VALIDATION_SPEAKERS
        )
    ].sort_values(
        ["speaker_id", "video_id"]
    ).reset_index(drop=True)

    # --------------------------------------
    # CREATE TEST DATASET
    # --------------------------------------

    test_df = df[
        df["speaker_id"].isin(
            TEST_SPEAKERS
        )
    ].sort_values(
        ["speaker_id", "video_id"]
    ).reset_index(drop=True)

    splits = {

        "train": train_df,

        "validation": validation_df,

        "test": test_df

    }

    # --------------------------------------
    # VERIFY SAMPLE COUNTS
    # --------------------------------------

    expected_counts = {

        "train": 19980,

        "validation": 1000,

        "test": 1000

    }

    for name, split in splits.items():

        if len(split) != expected_counts[name]:

            raise RuntimeError(
                f"Unexpected {name} sample count."
            )

    # --------------------------------------
    # VERIFY SAMPLE LEAKAGE
    # --------------------------------------

    train_keys = sample_keys(train_df)

    validation_keys = sample_keys(
        validation_df
    )

    test_keys = sample_keys(test_df)

    if (
        train_keys & validation_keys
        or train_keys & test_keys
        or validation_keys & test_keys
    ):

        raise RuntimeError(
            "Sample leakage detected."
        )

    combined_keys = (
        train_keys
        | validation_keys
        | test_keys
    )

    if combined_keys != sample_keys(df):

        raise RuntimeError(
            "Samples lost during splitting."
        )

    # --------------------------------------
    # VERIFY V1 BENCHMARK CONSISTENCY
    # --------------------------------------

    verify_v1_evaluation_split(
        validation_df,
        "validation"
    )

    verify_v1_evaluation_split(
        test_df,
        "test"
    )

    # --------------------------------------
    # SAVE CSV AND PARQUET
    # --------------------------------------

    distribution = []

    for name, split in splits.items():

        split.to_csv(

            OUTPUT_DIR / f"{name}.csv",

            index=False
        )

        split.to_parquet(

            OUTPUT_DIR / f"{name}.parquet",

            index=False
        )

        distribution.append({

            "split": name,

            "samples": len(split),

            "speakers": int(
                split["speaker_id"].nunique()
            ),

            "percentage": (
                len(split) / len(df) * 100
            )

        })

    distribution_df = pd.DataFrame(
        distribution
    )

    distribution_df.to_csv(
        REPORT_DIR / "split_distribution.csv",
        index=False
    )

    # --------------------------------------
    # GENERATE VISUALIZATION
    # --------------------------------------

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    colors = [
        "seagreen",
        "steelblue",
        "goldenrod"
    ]

    axes[0].bar(
        distribution_df["split"],
        distribution_df["samples"],
        color=colors
    )

    axes[0].set_title(
        "Samples per Dataset Split"
    )

    axes[0].set_ylabel("Samples")

    axes[1].bar(
        distribution_df["split"],
        distribution_df["speakers"],
        color=colors
    )

    axes[1].set_title(
        "Speakers per Dataset Split"
    )

    axes[1].set_ylabel("Speakers")

    fig.suptitle(
        "LipSpeak AI V2 - Speaker-Independent Split"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "dataset_split.png",
        dpi=150
    )

    plt.close()

    # --------------------------------------
    # SAVE SUMMARY
    # --------------------------------------

    summary = {

        "dataset_version": "v2",

        "total_samples": len(df),

        "training_samples": len(train_df),

        "validation_samples": len(
            validation_df
        ),

        "testing_samples": len(test_df),

        "training_speakers": sort_speakers(
            TRAIN_SPEAKERS
        ),

        "validation_speakers": sort_speakers(
            VALIDATION_SPEAKERS
        ),

        "testing_speakers": sort_speakers(
            TEST_SPEAKERS
        ),

        "training_speaker_count": len(
            TRAIN_SPEAKERS
        ),

        "validation_speaker_count": len(
            VALIDATION_SPEAKERS
        ),

        "testing_speaker_count": len(
            TEST_SPEAKERS
        ),

        "speaker_leakage": False,

        "sample_leakage": False,

        "v1_validation_consistent": True,

        "v1_test_consistent": True,

        "random_seed": SEED,

        "split_passed": True

    }

    with open(
        OUTPUT_DIR / "split_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n========== DATASET SPLITS ==========")

    print(
        distribution_df.to_string(
            index=False
        )
    )

    print("\n========== SPLIT SUMMARY ==========")

    print(json.dumps(summary, indent=4))

    print("\nDataset splitting completed.")

    print("Speaker leakage: NONE")

    print("Sample leakage: NONE")


if __name__ == "__main__":

    main()
