
import json
from pathlib import Path

import pandas as pd

from lipspeak.position_tokenizer import (
    GRIDPositionTokenizer
)


SOURCE_DIR = Path(
    "data/processed/v2/splits"
)

OUTPUT_DIR = Path(
    "data/processed/v3/splits"
)

REPORT_DIR = Path(
    "reports/v3/encoding"
)


EXPECTED_COUNTS = {
    "train": 19980,
    "validation": 1000
}


def encode_split(split, tokenizer):

    source = SOURCE_DIR / (
        f"{split}_encoded.csv"
    )

    df = pd.read_csv(source)

    expected = EXPECTED_COUNTS[split]

    if len(df) != expected:

        raise RuntimeError(
            f"Unexpected sample count: {split}"
        )

    if df.duplicated(
        ["speaker_id", "video_id"]
    ).any():

        raise RuntimeError(
            f"Duplicate samples: {split}"
        )

    if split == "validation":

        if set(df["speaker_id"]) != {"s5"}:

            raise RuntimeError(
                "Unexpected validation speaker."
            )

    elif split == "train":

        if {"s5", "s6"} & set(df["speaker_id"]):

            raise RuntimeError(
                "Speaker leakage detected."
            )

    all_labels = []

    for transcript in df["transcript"]:

        labels = tokenizer.encode(transcript)

        reconstructed = tokenizer.decode(labels)

        normalized = " ".join(
            transcript.lower().split()
        )

        if reconstructed != normalized:

            raise RuntimeError(
                "Tokenizer round-trip failed."
            )

        all_labels.append(labels)

    df["position_labels"] = [

        json.dumps(labels)

        for labels in all_labels
    ]

    for index, position in enumerate(
        tokenizer.positions
    ):

        column = f"{position}_label"

        df[column] = [
            labels[index]
            for labels in all_labels
        ]

        num_classes = tokenizer.num_classes[index]

        if not df[column].between(
            0, num_classes - 1
        ).all():

            raise RuntimeError(
                f"Invalid labels: {column}"
            )

    output = OUTPUT_DIR / (
        f"{split}_encoded.csv"
    )

    df.to_csv(
        output,
        index=False
    )

    df.to_parquet(
        output.with_suffix(".parquet"),
        index=False
    )

    distribution = {}

    for position in tokenizer.positions:

        counts = df[
            f"{position}_label"
        ].value_counts().sort_index()

        distribution[position] = {

            str(label): int(count)

            for label, count in counts.items()
        }

    summary = {

        "samples": len(df),

        "speakers": sorted(
            df["speaker_id"].unique().tolist()
        ),

        "speaker_count": int(
            df["speaker_id"].nunique()
        ),

        "position_targets_per_sample": 6,

        "class_distribution": distribution,

        "encoding_passed": True
    }

    print(
        f"{split}: "
        f"{len(df):,} samples encoded"
    )

    return summary


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    tokenizer = GRIDPositionTokenizer()

    results = {}

    # Deliberately exclude held-out test data.

    for split in ["train", "validation"]:

        results[split] = encode_split(
            split,
            tokenizer
        )

    train_speakers = set(
        results["train"]["speakers"]
    )

    validation_speakers = set(
        results["validation"]["speakers"]
    )

    if train_speakers & validation_speakers:

        raise RuntimeError(
            "Train-validation speaker leakage."
        )

    summary = {

        "dataset_version": "v3",

        "source_dataset_version": "v2",

        "total_encoded_samples": sum(
            result["samples"]
            for result in results.values()
        ),

        "num_positions": 6,

        "num_classes": tokenizer.num_classes,

        "total_classes": sum(
            tokenizer.num_classes
        ),

        "splits": results,

        "speaker_leakage": False,

        "test_dataset_loaded": False,

        "encoding_passed": True
    }

    with open(
        REPORT_DIR / "encoding_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nV3 POSITION ENCODING SUMMARY\n")

    print(json.dumps(summary, indent=4))

    print("\nPosition encoding: PASSED")


if __name__ == "__main__":

    main()
