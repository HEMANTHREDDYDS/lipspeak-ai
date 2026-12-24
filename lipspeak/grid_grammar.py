
import string

from functools import lru_cache


GRID_GRAMMAR = (
    ("bin", "lay", "place", "set"),

    ("blue", "green", "red", "white"),

    ("at", "by", "in", "with"),

    tuple(
        char
        for char in string.ascii_lowercase
        if char != "w"
    ),

    (
        "zero", "one", "two", "three",
        "four", "five", "six", "seven",
        "eight", "nine"
    ),

    ("again", "now", "please", "soon")
)


@lru_cache(maxsize=100000)
def is_valid_prefix(text):

    words = text.split(" ")

    if len(words) > len(GRID_GRAMMAR):
        return False

    # Completed words must be valid

    for position, word in enumerate(words[:-1]):

        if word not in GRID_GRAMMAR[position]:
            return False

    # Current word can be incomplete

    current_position = len(words) - 1
    current_word = words[-1]

    return any(
        word.startswith(current_word)
        for word in GRID_GRAMMAR[current_position]
    )


def is_valid_sentence(text):

    words = text.split(" ")

    if len(words) != len(GRID_GRAMMAR):
        return False

    return all(
        word in GRID_GRAMMAR[position]
        for position, word in enumerate(words)
    )


def main():

    valid_examples = [
        "set blue by a seven now",
        "bin green in m eight now",
        "lay red with r seven soon"
    ]

    invalid_examples = [
        "set yellow by a seven now",
        "set blue by seven now",
        "set blue by w seven now"
    ]

    print("========== VALID SENTENCES ==========")

    for sentence in valid_examples:

        assert is_valid_sentence(sentence)

        print(sentence, "-> PASS")

    print("\n========== INVALID SENTENCES ==========")

    for sentence in invalid_examples:

        assert not is_valid_sentence(sentence)

        print(sentence, "-> REJECTED")

    assert is_valid_prefix("set bl")
    assert is_valid_prefix("set blue by ")
    assert not is_valid_prefix("set yellow")

    combinations = 1

    for position in GRID_GRAMMAR:
        combinations *= len(position)

    print("\nPossible sentences:", combinations)
    print("Grammar tests passed!")


if __name__ == "__main__":
    main()
