
from pathlib import Path
import json

import pandas as pd

from lipspeak.tokenizer import CharacterTokenizer


SPLIT_DIR = Path("data/processed/splits")

tokenizer = CharacterTokenizer()


def minimum_ctc_frames(tokens):

    repeated = sum(
        tokens[i] == tokens[i - 1]
        for i in range(1, len(tokens))
    )

    return len(tokens) + repeated


def main():

    summary = {}

    for split in ["train", "validation", "test"]:

        df = pd.read_csv(
            SPLIT_DIR / f"{split}.csv"
        )

        encoded = [
            tokenizer.encode(text)
            for text in df["transcript"]
        ]

        df["token_ids"] = [
            json.dumps(tokens)
            for tokens in encoded
        ]

        df["target_length"] = [
            len(tokens)
            for tokens in encoded
        ]

        df["minimum_ctc_frames"] = [
            minimum_ctc_frames(tokens)
            for tokens in encoded
        ]

        df["input_length"] = df["roi_frames"]

        assert (
            df["minimum_ctc_frames"]
            <= df["input_length"]
        ).all()

        assert all(
            tokenizer.blank_id not in tokens
            for tokens in encoded
        )

        assert all(
            tokenizer.decode(tokens) == text
            for tokens, text in zip(
                encoded,
                df["transcript"]
            )
        )

        df.to_csv(
            SPLIT_DIR / f"{split}_encoded.csv",
            index=False
        )

        df.to_parquet(
            SPLIT_DIR / f"{split}_encoded.parquet",
            index=False
        )

        summary[split] = {
            "samples": len(df),
            "minimum_target_length": int(
                df["target_length"].min()
            ),
            "maximum_target_length": int(
                df["target_length"].max()
            ),
            "average_target_length": float(
                df["target_length"].mean()
            ),
            "maximum_required_ctc_frames": int(
                df["minimum_ctc_frames"].max()
            )
        }

    with open(
        SPLIT_DIR / "encoding_summary.json",
        "w"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\n========== ENCODING SUMMARY ==========")

    print(json.dumps(summary, indent=4))

    print("\nCTC compatibility checks: PASSED")
    print("Transcript round-trip checks: PASSED")
    print("Dataset encoding completed!")


if __name__ == "__main__":
    main()
