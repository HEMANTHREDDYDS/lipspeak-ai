
import json
import hashlib
from pathlib import Path

import pandas as pd

from lipspeak.position_tokenizer import (
    GRIDPositionTokenizer
)

from lipspeak.grid_grammar import (
    is_valid_sentence
)


SOURCE_PATH = Path(
    "data/processed/v2/splits/test_encoded.csv"
)

TRAIN_PATH = Path(
    "data/processed/v3/splits/train_encoded.csv"
)

VALIDATION_PATH = Path(
    "data/processed/v3/splits/validation_encoded.csv"
)

OUTPUT_DIR = Path(
    "data/processed/v3/splits"
)

REPORT_DIR = Path(
    "reports/final/test"
)

CONFIG_PATH = Path(
    "configs/final/model_config.json"
)

MANIFEST_PATH = Path(
    "models/final/model_manifest.json"
)

POSITIONS = [
    "command",
    "colour",
    "preposition",
    "letter",
    "digit",
    "adverb"
]


def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def normalize(text):

    return " ".join(
        text.lower().split()
    )


def sample_keys(df):

    return set(
        zip(
            df["speaker_id"],
            df["video_id"]
        )
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(CONFIG_PATH) as file:
        config = json.load(file)

    with open(MANIFEST_PATH) as file:
        manifest = json.load(file)

    assert manifest["model_frozen"]

    checkpoint_path = Path(
        config["checkpoint_path"]
    )

    assert (
        calculate_sha256(checkpoint_path)
        == manifest["sha256"]
    ), "Frozen checkpoint integrity failed."

    assert config["checkpoint_epoch"] == 7

    assert config["decoder"]["beam_width"] == 5

    assert config["decoder"]["candidate_count"] == 8

    assert config["decoder"]["beta"] == 3.0

    print("Frozen model integrity: VERIFIED")

    train = pd.read_csv(TRAIN_PATH)

    validation = pd.read_csv(
        VALIDATION_PATH
    )

    test = pd.read_csv(SOURCE_PATH)

    assert len(train) == 19980

    assert len(validation) == 1000

    assert len(test) == 1000

    train_speakers = set(
        train["speaker_id"]
    )

    validation_speakers = set(
        validation["speaker_id"]
    )

    test_speakers = set(
        test["speaker_id"]
    )

    assert len(train_speakers) == 20

    assert validation_speakers == {"s5"}

    assert test_speakers == {"s6"}

    # Speaker leakage checks.

    assert train_speakers.isdisjoint(
        validation_speakers
    )

    assert train_speakers.isdisjoint(
        test_speakers
    )

    assert validation_speakers.isdisjoint(
        test_speakers
    )

    # Sample leakage checks.

    assert sample_keys(train).isdisjoint(
        sample_keys(test)
    )

    assert sample_keys(validation).isdisjoint(
        sample_keys(test)
    )

    assert not test.duplicated(
        ["speaker_id", "video_id"]
    ).any()

    assert test["transcript"].notna().all()

    assert test["transcript"].map(
        is_valid_sentence
    ).all()

    tokenizer = GRIDPositionTokenizer()

    assert list(tokenizer.num_classes) == [
        4, 4, 4, 25, 10, 4
    ]

    labels = []

    missing_rois = []

    for _, row in test.iterrows():

        transcript = normalize(
            row["transcript"]
        )

        encoded = tokenizer.encode(
            transcript
        )

        decoded = tokenizer.decode(
            encoded
        )

        assert decoded == transcript

        assert len(encoded) == 6

        for index, label in enumerate(
            encoded
        ):

            assert (
                0 <= label
                < tokenizer.num_classes[index]
            )

        labels.append(encoded)

        roi_path = Path(
            row["roi_path"]
        )

        if not roi_path.is_file():

            missing_rois.append(
                str(roi_path)
            )

    if missing_rois:

        raise FileNotFoundError(
            f"Missing ROI files: "
            f"{missing_rois[:10]}"
        )

    test["position_labels"] = [

        json.dumps(label)

        for label in labels
    ]

    for index, position in enumerate(
        POSITIONS
    ):

        test[f"{position}_label"] = [

            label[index]

            for label in labels
        ]

    assert test["input_length"].eq(75).all()

    assert (

        test["minimum_ctc_frames"]

        <= test["input_length"]

    ).all()

    test = test.sort_values(
        ["speaker_id", "video_id"]
    ).reset_index(drop=True)

    csv_path = (
        OUTPUT_DIR / "test_encoded.csv"
    )

    parquet_path = (
        OUTPUT_DIR / "test_encoded.parquet"
    )

    test.to_csv(
        csv_path,
        index=False
    )

    test.to_parquet(
        parquet_path,
        index=False
    )

    class_distribution = {}

    for position in POSITIONS:

        counts = test[
            f"{position}_label"
        ].value_counts().sort_index()

        class_distribution[position] = {

            str(label): int(count)

            for label, count in counts.items()
        }

    summary = {

        "model": "LipSpeakNetV3",

        "model_version": "3.0.0",

        "dataset": "test",

        "dataset_version": "v3",

        "checkpoint_epoch": 7,

        "training_samples": len(train),

        "validation_samples": len(validation),

        "test_samples": len(test),

        "test_speakers": sorted(
            test_speakers
        ),

        "position_targets_per_sample": 6,

        "total_position_targets":
            len(test) * 6,

        "num_classes": list(
            tokenizer.num_classes
        ),

        "class_distribution":
            class_distribution,

        "speaker_leakage": False,

        "sample_leakage": False,

        "missing_roi_files": 0,

        "checkpoint_integrity_verified": True,

        "decoder": config["decoder"],

        "test_metadata_prepared": True,

        "test_model_inference_performed": False,

        "model_weights_updated": False,

        "test_csv_path": str(csv_path),

        "test_csv_sha256":
            calculate_sha256(csv_path),

        "preparation_passed": True
    }

    with open(
        REPORT_DIR / "test_preparation_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nTEST DATASET PREPARATION COMPLETED\n")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )


if __name__ == "__main__":

    main()
