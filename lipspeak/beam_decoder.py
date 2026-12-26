
import math

import numpy as np
import torch

from lipspeak.tokenizer import CharacterTokenizer

from lipspeak.grid_grammar import (
    is_valid_prefix,
    is_valid_sentence
)


NEG_INF = float("-inf")


def log_add(a, b):

    if a == NEG_INF:
        return b

    if b == NEG_INF:
        return a

    maximum = max(a, b)

    return maximum + math.log1p(
        math.exp(-abs(a - b))
    )


class CTCBeamSearchDecoder:

    def __init__(
        self,
        beam_width=25,
        grammar_constrained=False
    ):

        if beam_width < 1:
            raise ValueError("Invalid beam width")

        self.beam_width = beam_width

        self.grammar_constrained = (
            grammar_constrained
        )

        self.tokenizer = CharacterTokenizer()

        self.blank_id = self.tokenizer.blank_id

        self.id_to_char = (
            self.tokenizer.id_to_char
        )

    def prefix_to_text(self, prefix):

        return "".join(
            self.id_to_char[token]
            for token in prefix
        )

    def decode_single(self, log_probs):

        # prefix -> (blank probability,
        #            non-blank probability)

        beams = {
            (): (0.0, NEG_INF)
        }

        for frame in log_probs:

            next_beams = {}

            def update(
                prefix,
                blank=NEG_INF,
                non_blank=NEG_INF
            ):

                old_blank, old_non_blank = (
                    next_beams.get(
                        prefix,
                        (NEG_INF, NEG_INF)
                    )
                )

                next_beams[prefix] = (
                    log_add(old_blank, blank),
                    log_add(
                        old_non_blank,
                        non_blank
                    )
                )

            for prefix, probabilities in beams.items():

                p_blank, p_non_blank = probabilities

                total = log_add(
                    p_blank,
                    p_non_blank
                )

                # 1. Blank token

                update(
                    prefix,
                    blank=total + float(
                        frame[self.blank_id]
                    )
                )

                last_token = (
                    prefix[-1]
                    if prefix
                    else None
                )

                # 2. Character tokens

                for token in range(len(frame)):

                    if token == self.blank_id:
                        continue

                    probability = float(
                        frame[token]
                    )

                    new_prefix = prefix + (token,)

                    if token == last_token:

                        # Repeated token without
                        # blank keeps same prefix

                        if p_non_blank != NEG_INF:

                            update(
                                prefix,
                                non_blank=(
                                    p_non_blank
                                    + probability
                                )
                            )

                        # Repeated token after blank
                        # creates a new character

                        extension_score = (
                            p_blank + probability
                        )

                    else:

                        extension_score = (
                            total + probability
                        )

                    if extension_score == NEG_INF:
                        continue

                    if self.grammar_constrained:

                        text = self.prefix_to_text(
                            new_prefix
                        )

                        if not is_valid_prefix(text):
                            continue

                    update(
                        new_prefix,
                        non_blank=extension_score
                    )

            # Keep highest scoring candidates

            ranked = sorted(
                next_beams.items(),
                key=lambda item: log_add(
                    item[1][0],
                    item[1][1]
                ),
                reverse=True
            )

            beams = dict(
                ranked[:self.beam_width]
            )

        ranked = sorted(
            beams.items(),
            key=lambda item: log_add(
                item[1][0],
                item[1][1]
            ),
            reverse=True
        )

        if self.grammar_constrained:

            for prefix, _ in ranked:

                text = self.prefix_to_text(prefix)

                if is_valid_sentence(text):
                    return text

        # If no complete grammatical candidate
        # survives, return the best prefix.

        if ranked:

            return self.prefix_to_text(
                ranked[0][0]
            ).strip()

        return ""

    @torch.no_grad()
    def decode(self, logits):

        log_probs = (
            logits.float()
            .log_softmax(dim=-1)
            .cpu()
            .numpy()
        )

        return [
            self.decode_single(sample)
            for sample in log_probs
        ]


def main():

    tokenizer = CharacterTokenizer()

    decoder = CTCBeamSearchDecoder(
        beam_width=25
    )

    # Synthetic CTC test with repeated characters

    expected = "green"

    tokens = [tokenizer.blank_id]

    for char in expected:

        token = tokenizer.char_to_id[char]

        tokens.extend([
            token,
            token,
            tokenizer.blank_id
        ])

    logits = torch.full(
        (1, len(tokens), tokenizer.vocab_size),
        -10.0
    )

    for time_step, token in enumerate(tokens):

        logits[0, time_step, token] = 10.0

    prediction = decoder.decode(logits)[0]

    print("Expected: ", expected)
    print("Predicted:", prediction)

    assert prediction == expected

    # Grammar-constrained synthetic test

    expected = "set blue by a seven now"

    tokens = [tokenizer.blank_id]

    for char in expected:

        tokens.extend([
            tokenizer.char_to_id[char],
            tokenizer.blank_id
        ])

    logits = torch.full(
        (1, len(tokens), tokenizer.vocab_size),
        -10.0
    )

    for time_step, token in enumerate(tokens):

        logits[0, time_step, token] = 10.0

    grammar_decoder = CTCBeamSearchDecoder(
        beam_width=25,
        grammar_constrained=True
    )

    prediction = grammar_decoder.decode(logits)[0]

    print("\nExpected: ", expected)
    print("Predicted:", prediction)

    assert prediction == expected

    print("\nAll beam search tests passed!")


if __name__ == "__main__":
    main()
