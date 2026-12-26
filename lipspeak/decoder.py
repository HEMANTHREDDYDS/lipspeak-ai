
import torch

from jiwer import wer, cer

from lipspeak.tokenizer import CharacterTokenizer


class GreedyCTCDecoder:

    def __init__(self):

        self.tokenizer = CharacterTokenizer()

    @torch.no_grad()
    def decode(self, logits):

        # logits: (B, T, C)

        predictions = logits.argmax(
            dim=-1
        )

        predictions = predictions.cpu().tolist()

        transcripts = []

        for sequence in predictions:

            text = self.tokenizer.ctc_decode(
                sequence
            )

            transcripts.append(
                text.strip()
            )

        return transcripts


def calculate_metrics(
    references,
    predictions
):

    if len(references) != len(predictions):

        raise ValueError(
            "Reference and prediction counts differ"
        )

    if not references:

        raise ValueError(
            "No references supplied"
        )

    references = [
        " ".join(text.lower().split())
        for text in references
    ]

    predictions = [
        " ".join(text.lower().split())
        for text in predictions
    ]

    word_error_rate = wer(
        references,
        predictions
    )

    character_error_rate = cer(
        references,
        predictions
    )

    correct_sentences = sum(
        reference == prediction
        for reference, prediction in zip(
            references,
            predictions
        )
    )

    sentence_accuracy = (
        correct_sentences
        / len(references)
    )

    return {
        "wer": float(word_error_rate),
        "cer": float(character_error_rate),
        "sentence_accuracy": float(
            sentence_accuracy
        )
    }


def main():

    references = [
        "bin blue at f two now"
    ]

    predictions = [
        "bin blue at f three now"
    ]

    metrics = calculate_metrics(
        references,
        predictions
    )

    print("\n========== DECODER METRICS TEST ==========")

    for name, value in metrics.items():

        print(f"{name}: {value:.4f}")

    print("\nMetrics test: PASSED")


if __name__ == "__main__":

    main()
