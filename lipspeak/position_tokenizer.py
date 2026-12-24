
import json
from pathlib import Path

from lipspeak.grid_grammar import GRID_GRAMMAR


POSITION_NAMES = (
    "command",
    "colour",
    "preposition",
    "letter",
    "digit",
    "adverb"
)


class GRIDPositionTokenizer:

    def __init__(self):

        self.positions = POSITION_NAMES

        self.vocabularies = {
            name: list(words)
            for name, words in zip(
                self.positions,
                GRID_GRAMMAR
            )
        }

        self.word_to_id = {
            name: {
                word: index
                for index, word in enumerate(words)
            }
            for name, words in self.vocabularies.items()
        }

        self.id_to_word = {
            name: {
                index: word
                for index, word in enumerate(words)
            }
            for name, words in self.vocabularies.items()
        }

        self.num_classes = [
            len(self.vocabularies[name])
            for name in self.positions
        ]

    def encode(self, transcript):

        words = transcript.lower().strip().split()

        if len(words) != 6:

            raise ValueError(
                f"Expected six words: {transcript}"
            )

        labels = []

        for position, word in zip(
            self.positions,
            words
        ):

            mapping = self.word_to_id[position]

            if word not in mapping:

                raise ValueError(
                    f"Invalid word '{word}' "
                    f"for position '{position}'"
                )

            labels.append(mapping[word])

        return labels

    def decode(self, labels):

        if len(labels) != 6:

            raise ValueError(
                "Expected six position labels."
            )

        words = []

        for position, label in zip(
            self.positions,
            labels
        ):

            label = int(label)

            mapping = self.id_to_word[position]

            if label not in mapping:

                raise ValueError(
                    f"Invalid class {label} "
                    f"for position {position}"
                )

            words.append(mapping[label])

        return " ".join(words)

    def save(self, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        config = {

            "positions": list(self.positions),

            "vocabularies": self.vocabularies,

            "num_classes": self.num_classes,

            "word_to_id": self.word_to_id,

            "total_classes": sum(
                self.num_classes
            )
        }

        with open(path, "w") as file:

            json.dump(
                config,
                file,
                indent=4
            )


def main():

    tokenizer = GRIDPositionTokenizer()

    print("\nGRID POSITION TOKENIZER\n")

    for position in tokenizer.positions:

        vocabulary = tokenizer.vocabularies[
            position
        ]

        print(
            f"{position:15s}: "
            f"{len(vocabulary):2d} classes"
        )

        print(" ", vocabulary)

    transcript = "place red in b nine now"

    labels = tokenizer.encode(transcript)

    reconstructed = tokenizer.decode(labels)

    assert reconstructed == transcript

    assert tokenizer.num_classes == [
        4, 4, 4, 25, 10, 4
    ]

    print("\nTOKENIZER TEST")

    print("Transcript:", transcript)

    print("Position labels:", labels)

    print("Decoded:", reconstructed)

    print("Total classes:", sum(
        tokenizer.num_classes
    ))

    tokenizer.save(
        "models/v3/position_tokenizer.json"
    )

    print("\nTokenizer validation: PASSED")

    print(
        "Saved to: "
        "models/v3/position_tokenizer.json"
    )


if __name__ == "__main__":

    main()
