
from pathlib import Path
import json
import string

import pandas as pd


class CharacterTokenizer:

    def __init__(self):

        self.blank_token = "<blank>"
        self.blank_id = 0

        self.tokens = [
            self.blank_token,
            " "
        ] + list(string.ascii_lowercase)

        self.char_to_id = {
            char: index
            for index, char in enumerate(self.tokens)
        }

        self.id_to_char = {
            index: char
            for index, char in enumerate(self.tokens)
        }

        self.vocab_size = len(self.tokens)

    def encode(self, text):

        text = " ".join(
            text.lower().strip().split()
        )

        unknown = set(text) - set(self.char_to_id)

        if unknown:

            raise ValueError(
                f"Unknown characters: {unknown}"
            )

        return [
            self.char_to_id[char]
            for char in text
        ]

    def decode(self, token_ids):

        return "".join(
            self.id_to_char[int(token)]
            for token in token_ids
            if int(token) != self.blank_id
        )

    def ctc_decode(self, token_ids):

        result = []
        previous = None

        for token in token_ids:

            token = int(token)

            if (
                token != self.blank_id
                and token != previous
            ):

                result.append(
                    self.id_to_char[token]
                )

            previous = token

        return "".join(result)

    def save(self, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        config = {
            "blank_token": self.blank_token,
            "blank_id": self.blank_id,
            "vocab_size": self.vocab_size,
            "tokens": self.tokens,
            "char_to_id": self.char_to_id
        }

        with open(path, "w") as file:

            json.dump(config, file, indent=4)


def main():

    tokenizer = CharacterTokenizer()

    train_df = pd.read_csv(
        "data/processed/splits/train.csv"
    )

    train_characters = set(
        "".join(train_df["transcript"])
    )

    unknown = (
        train_characters
        - set(tokenizer.char_to_id)
    )

    assert not unknown, (
        f"Unexpected characters: {unknown}"
    )

    tokenizer.save(
        "models/tokenizer.json"
    )

    text = "bin blue at f two now"

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    print("\n========== TOKENIZER SUMMARY ==========")

    print("Vocabulary size:", tokenizer.vocab_size)
    print("CTC blank ID:", tokenizer.blank_id)

    print("\nVocabulary:")

    for char, index in tokenizer.char_to_id.items():

        print(repr(char), "->", index)

    print("\nOriginal text:", text)
    print("Encoded tokens:", encoded)
    print("Decoded text:", decoded)

    assert decoded == text

    # Test CTC decoding with repeated characters

    sample_ctc = [3, 3, 0, 10, 10, 0, 15]

    print("\nCTC input:", sample_ctc)

    print(
        "CTC decoded:",
        tokenizer.ctc_decode(sample_ctc)
    )

    assert tokenizer.ctc_decode(sample_ctc) == "bin"

    print("\nTokenizer tests: PASSED")


if __name__ == "__main__":
    main()
