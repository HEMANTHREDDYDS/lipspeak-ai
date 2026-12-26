
import math

import torch
import torch.nn.functional as F

from lipspeak.tokenizer import CharacterTokenizer
from lipspeak.grid_grammar import (
    GRID_GRAMMAR,
    is_valid_sentence
)
from lipspeak.beam_decoder import CTCBeamSearchDecoder


class HybridCTCPositionDecoder:

    def __init__(
        self,
        beam_width=10,
        candidate_count=32
    ):

        if beam_width <= 0 or candidate_count <= 0:
            raise ValueError(
                "Decoder sizes must be positive."
            )

        self.beam_width = beam_width
        self.candidate_count = candidate_count

        self.tokenizer = CharacterTokenizer()

        self.grammar_decoder = CTCBeamSearchDecoder(
            beam_width=beam_width,
            grammar_constrained=True
        )

        self.word_to_index = [
            {
                word: index
                for index, word in enumerate(words)
            }
            for words in GRID_GRAMMAR
        ]

    def generate_position_candidates(
        self,
        position_log_probs
    ):

        candidates = [((), 0.0)]

        for position, words in enumerate(
            GRID_GRAMMAR
        ):

            expanded = []

            probabilities = (
                position_log_probs[position].tolist()
            )

            for prefix, score in candidates:

                for index, word in enumerate(words):

                    expanded.append((
                        prefix + (word,),
                        score + probabilities[index]
                    ))

            expanded.sort(
                key=lambda item: item[1],
                reverse=True
            )

            candidates = expanded[
                :self.candidate_count
            ]

        return {
            " ".join(words): score
            for words, score in candidates
        }

    def position_score(
        self,
        sentence,
        position_log_probs
    ):

        if not is_valid_sentence(sentence):
            return float("-inf")

        score = 0.0

        for position, word in enumerate(
            sentence.split()
        ):

            index = self.word_to_index[
                position
            ][word]

            score += float(
                position_log_probs[position][index]
            )

        return score

    def calculate_ctc_scores(
        self,
        ctc_log_probs,
        sentences
    ):

        encoded = [
            self.tokenizer.encode(sentence)
            for sentence in sentences
        ]

        count = len(encoded)
        frames = ctc_log_probs.shape[0]

        targets = torch.tensor(
            [
                token
                for sequence in encoded
                for token in sequence
            ],
            dtype=torch.long
        )

        target_lengths = torch.tensor(
            [len(sequence) for sequence in encoded],
            dtype=torch.long
        )

        input_lengths = torch.full(
            (count,),
            frames,
            dtype=torch.long
        )

        # Shape: time, candidates, vocabulary.
        repeated_log_probs = (
            ctc_log_probs
            .unsqueeze(1)
            .expand(-1, count, -1)
            .contiguous()
        )

        losses = F.ctc_loss(
            repeated_log_probs,
            targets,
            input_lengths,
            target_lengths,
            blank=self.tokenizer.blank_id,
            reduction="none",
            zero_infinity=False
        )

        # Negative CTC loss is the sequence
        # log probability.
        return (-losses).tolist()

    @torch.inference_mode()
    def score_batch(
        self,
        ctc_logits,
        position_logits
    ):

        ctc_logits = (
            ctc_logits.detach().float().cpu()
        )

        ctc_log_probs = ctc_logits.log_softmax(
            dim=-1
        )

        position_log_probs = [
            logits.detach()
            .float()
            .cpu()
            .log_softmax(dim=-1)
            for logits in position_logits
        ]

        grammar_predictions = (
            self.grammar_decoder.decode(
                ctc_logits
            )
        )

        results = []

        for index in range(
            ctc_logits.shape[0]
        ):

            sample_position_probs = [
                probabilities[index]
                for probabilities in position_log_probs
            ]

            candidates = (
                self.generate_position_candidates(
                    sample_position_probs
                )
            )

            position_prediction = max(
                candidates,
                key=candidates.get
            )

            grammar_prediction = (
                grammar_predictions[index].strip()
            )

            if is_valid_sentence(
                grammar_prediction
            ):

                candidates[grammar_prediction] = (
                    self.position_score(
                        grammar_prediction,
                        sample_position_probs
                    )
                )

            sentences = list(candidates)

            ctc_scores = self.calculate_ctc_scores(
                ctc_log_probs[index],
                sentences
            )

            scored_candidates = []

            for sentence, ctc_score in zip(
                sentences,
                ctc_scores
            ):

                if not math.isfinite(ctc_score):
                    continue

                scored_candidates.append({
                    "sentence": sentence,
                    "ctc_score": ctc_score,
                    "position_score": candidates[
                        sentence
                    ]
                })

            if not scored_candidates:

                raise RuntimeError(
                    "No finite hybrid candidate scores."
                )

            results.append({
                "grammar_prediction":
                    grammar_prediction,

                "position_prediction":
                    position_prediction,

                "candidates":
                    scored_candidates
            })

        return results

    @staticmethod
    def select_candidate(
        sample,
        beta=1.0
    ):

        if beta < 0:
            raise ValueError(
                "Beta must be non-negative."
            )

        best = max(
            sample["candidates"],
            key=lambda candidate: (
                candidate["ctc_score"]
                + beta * candidate["position_score"]
            )
        )

        return best["sentence"]

    def decode(
        self,
        ctc_logits,
        position_logits,
        beta=1.0
    ):

        scored = self.score_batch(
            ctc_logits,
            position_logits
        )

        return [
            self.select_candidate(
                sample,
                beta=beta
            )
            for sample in scored
        ]
