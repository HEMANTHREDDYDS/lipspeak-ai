
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from lipspeak.tokenizer import CharacterTokenizer


# ==========================================
# CONFIGURATION
# ==========================================

SPLIT_DIR = Path(
    "data/processed/v2/splits"
)

TOKENIZER_PATH = Path(
    "models/v2/tokenizer.json"
)

SPLITS = [
    "train",
    "validation",
    "test"
]

EXPECTED_COUNTS = {

    "train": 19980,

    "validation": 1000,

    "test": 1000

}

EXPECTED_INPUT_FRAMES = 75

EXPECTED_VOCAB_SIZE = 28


# ==========================================
# CALCULATE MINIMUM CTC TIMESTEPS
# ==========================================

def minimum_ctc_frames(token_ids):

    repeated_tokens = sum(

        token_ids[i] == token_ids[i - 1]

        for i in range(
            1,
            len(token_ids)
        )

    )

    return (
        len(token_ids)
        + repeated_tokens
    )


# ==========================================
# VERIFY TOKENIZER
# ==========================================

def verify_tokenizer(tokenizer):

    with open(TOKENIZER_PATH) as file:

        config = json.load(file)

    if tokenizer.vocab_size != EXPECTED_VOCAB_SIZE:

        raise RuntimeError(
            "Unexpected vocabulary size."
        )

    if tokenizer.blank_id != 0:

        raise RuntimeError(
            "Incorrect CTC blank token."
        )

    if (
        tokenizer.char_to_id
        != config["char_to_id"]
    ):

        raise RuntimeError(
            "Tokenizer differs from V1 configuration."
        )

    print(
        "Tokenizer vocabulary:",
        tokenizer.vocab_size
    )

    print(
        "CTC blank ID:",
        tokenizer.blank_id
    )


# ==========================================
# ENCODE INDIVIDUAL DATASET
# ==========================================

def encode_split(
    split_name,
    tokenizer
):

    path = (
        SPLIT_DIR
        / f"{split_name}.csv"
    )

    df = pd.read_csv(path)

    if len(df) != EXPECTED_COUNTS[split_name]:

        raise RuntimeError(
            f"Unexpected {split_name} size."
        )

    records = []

    for row in tqdm(

        df.itertuples(index=False),

        total=len(df),

        desc=f"Encoding {split_name}"

    ):

        transcript = " ".join(
            row.transcript.lower().split()
        )

        token_ids = [
            int(token)
            for token in tokenizer.encode(
                transcript
            )
        ]

        if not token_ids:

            raise ValueError(
                f"Empty target: {row.video_id}"
            )

        if tokenizer.blank_id in token_ids:

            raise ValueError(
                "CTC blank found in target sequence."
            )

        if any(

            token < 0
            or token >= tokenizer.vocab_size

            for token in token_ids

        ):

            raise ValueError(
                "Token ID outside vocabulary."
            )

        decoded = tokenizer.decode(
            token_ids
        )

        if decoded != transcript:

            raise ValueError(
                f"Tokenizer round-trip failed: "
                f"{row.video_id}"
            )

        target_length = len(
            token_ids
        )

        input_length = int(
            row.roi_frames
        )

        required_frames = minimum_ctc_frames(
            token_ids
        )

        if input_length != EXPECTED_INPUT_FRAMES:

            raise ValueError(
                "Unexpected video tensor length."
            )

        if required_frames > input_length:

            raise ValueError(
                f"Insufficient CTC frames: "
                f"{row.video_id}"
            )

        records.append({

            **row._asdict(),

            "token_ids": json.dumps(
                token_ids
            ),

            "target_length": target_length,

            "minimum_ctc_frames":
                required_frames,

            "input_length": input_length

        })

    encoded = pd.DataFrame(records)

    encoded.to_csv(

        SPLIT_DIR
        / f"{split_name}_encoded.csv",

        index=False
    )

    encoded.to_parquet(

        SPLIT_DIR
        / f"{split_name}_encoded.parquet",

        index=False
    )

    summary = {

        "samples": len(encoded),

        "minimum_target_length": int(
            encoded["target_length"].min()
        ),

        "maximum_target_length": int(
            encoded["target_length"].max()
        ),

        "average_target_length": float(
            encoded["target_length"].mean()
        ),

        "maximum_required_ctc_frames": int(
            encoded["minimum_ctc_frames"].max()
        ),

        "minimum_input_length": int(
            encoded["input_length"].min()
        ),

        "maximum_input_length": int(
            encoded["input_length"].max()
        ),

        "ctc_validation_passed": True

    }

    return summary


# ==========================================
# MAIN PIPELINE
# ==========================================

def main():

    print("\n====================================")

    print("LIPSPEAK AI V2 - CTC ENCODING")

    print("====================================")

    with open(
        SPLIT_DIR / "split_summary.json"
    ) as file:

        split_summary = json.load(file)

    if not split_summary["split_passed"]:

        raise RuntimeError(
            "Dataset splitting has not passed."
        )

    tokenizer = CharacterTokenizer()

    verify_tokenizer(tokenizer)

    results = {}

    for split_name in SPLITS:

        results[split_name] = encode_split(
            split_name,
            tokenizer
        )

    total_samples = sum(

        result["samples"]

        for result in results.values()

    )

    if total_samples != 21980:

        raise RuntimeError(
            "Encoded sample count mismatch."
        )

    summary = {

        "dataset_version": "v2",

        "total_encoded_samples": total_samples,

        "vocab_size": tokenizer.vocab_size,

        "blank_id": tokenizer.blank_id,

        "splits": results,

        "encoding_passed": True

    }

    with open(
        SPLIT_DIR / "encoding_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n========== ENCODING SUMMARY ==========")

    print(json.dumps(summary, indent=4))

    print("\nAll transcripts encoded successfully.")

    print("CTC sequence validation: PASSED")


if __name__ == "__main__":

    main()
