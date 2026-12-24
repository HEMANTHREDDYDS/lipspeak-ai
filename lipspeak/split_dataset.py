
from pathlib import Path
import json
import pandas as pd


DATA_PATH = Path(
    "data/processed/mouth_dataset.csv"
)

OUTPUT_DIR = Path(
    "data/processed/splits"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TRAIN_SPEAKERS = ["s1", "s2", "s3", "s4"]
VAL_SPEAKERS = ["s5"]
TEST_SPEAKERS = ["s6"]


def main():

    df = pd.read_csv(DATA_PATH)

    train_df = df[
        df["speaker_id"].isin(TRAIN_SPEAKERS)
    ].copy()

    val_df = df[
        df["speaker_id"].isin(VAL_SPEAKERS)
    ].copy()

    test_df = df[
        df["speaker_id"].isin(TEST_SPEAKERS)
    ].copy()

    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"

    train_df = train_df.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_speakers = set(train_df["speaker_id"])
    val_speakers = set(val_df["speaker_id"])
    test_speakers = set(test_df["speaker_id"])

    # Speaker leakage checks

    assert train_speakers.isdisjoint(val_speakers)
    assert train_speakers.isdisjoint(test_speakers)
    assert val_speakers.isdisjoint(test_speakers)

    assert (
        len(train_df)
        + len(val_df)
        + len(test_df)
        == len(df)
    )

    assert not df.duplicated(
        ["speaker_id", "video_id"]
    ).any()

    splits = {
        "train": train_df,
        "validation": val_df,
        "test": test_df
    }

    for name, split_df in splits.items():

        split_df.to_csv(
            OUTPUT_DIR / f"{name}.csv",
            index=False
        )

        split_df.to_parquet(
            OUTPUT_DIR / f"{name}.parquet",
            index=False
        )

    summary = {
        "total_samples": len(df),
        "training_samples": len(train_df),
        "validation_samples": len(val_df),
        "testing_samples": len(test_df),
        "training_speakers": sorted(train_speakers),
        "validation_speakers": sorted(val_speakers),
        "testing_speakers": sorted(test_speakers),
        "speaker_leakage": False,
        "random_seed": 42
    }

    with open(
        OUTPUT_DIR / "split_summary.json",
        "w"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\n========== DATASET SPLIT SUMMARY ==========")

    print(json.dumps(summary, indent=4))

    print("\nSpeaker leakage checks: PASSED")
    print("Dataset splitting completed successfully!")


if __name__ == "__main__":
    main()
