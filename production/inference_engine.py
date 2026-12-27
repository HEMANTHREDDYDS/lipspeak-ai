
import threading
import time

import torch

from lipspeak.decoder import GreedyCTCDecoder

from lipspeak.hybrid_decoder_v3 import (
    HybridCTCPositionDecoder
)

from lipspeak.position_tokenizer import (
    GRIDPositionTokenizer
)

from lipspeak.grid_grammar import (
    is_valid_sentence
)

from production.config import (
    EXPECTED_INPUT_SHAPE,
    POSITION_NAMES
)

from production.model_loader import (
    load_frozen_model,
    synchronize
)


class LipSpeakInferenceEngine:

    def __init__(self, device="auto"):

        (
            self.model,
            self.device,
            self.config,
            self.model_information
        ) = load_frozen_model(device)

        decoder_config = self.config["decoder"]

        self.greedy_decoder = GreedyCTCDecoder()

        self.hybrid_decoder = HybridCTCPositionDecoder(

            beam_width=decoder_config["beam_width"],

            candidate_count=decoder_config[
                "candidate_count"
            ]
        )

        self.beta = decoder_config["beta"]

        self.position_tokenizer = GRIDPositionTokenizer()

        # Protect the existing temporary LSTM forward hook
        # from concurrent model requests.
        self.lock = threading.RLock()

    @torch.inference_mode()
    def predict(self, tensor):

        if tuple(tensor.shape) != EXPECTED_INPUT_SHAPE:

            raise ValueError(
                f"Invalid input shape: {tensor.shape}"
            )

        if tensor.dtype != torch.float32:

            raise ValueError(
                "Input tensor must be float32."
            )

        if not torch.isfinite(tensor).all():

            raise ValueError(
                "Input contains non-finite values."
            )

        if tensor.min().item() < -1.0001:

            raise ValueError(
                "Input normalization is invalid."
            )

        if tensor.max().item() > 1.0001:

            raise ValueError(
                "Input normalization is invalid."
            )

        with self.lock:

            return self._predict_locked(tensor)

    def _predict_locked(self, tensor):

        total_start = time.perf_counter()

        synchronize(self.device)

        transfer_start = time.perf_counter()

        tensor = tensor.to(self.device)

        synchronize(self.device)

        transfer_ms = (
            time.perf_counter() - transfer_start
        ) * 1000

        forward_start = time.perf_counter()

        outputs = self.model(tensor)

        synchronize(self.device)

        forward_ms = (
            time.perf_counter() - forward_start
        ) * 1000

        transfer_start = time.perf_counter()

        ctc_logits = (
            outputs["ctc_logits"]
            .detach()
            .float()
            .cpu()
        )

        position_logits = [

            logits.detach().float().cpu()

            for logits in outputs["position_logits"]
        ]

        attention = (
            outputs["attention_weights"]
            .detach()
            .float()
            .cpu()
        )

        transfer_ms += (
            time.perf_counter() - transfer_start
        ) * 1000

        if not torch.isfinite(ctc_logits).all():

            raise RuntimeError("Invalid CTC output.")

        if not all(
            torch.isfinite(x).all()
            for x in position_logits
        ):

            raise RuntimeError("Invalid position output.")

        if not torch.isfinite(attention).all():

            raise RuntimeError("Invalid attention output.")

        decoding_start = time.perf_counter()

        greedy_prediction = (
            self.greedy_decoder.decode(ctc_logits)[0]
        )

        scored_samples = self.hybrid_decoder.score_batch(

            ctc_logits,

            position_logits
        )

        sample = scored_samples[0]

        transcript = self.hybrid_decoder.select_candidate(

            sample,

            beta=self.beta
        )

        transcript = " ".join(
            transcript.lower().split()
        )

        decoding_ms = (
            time.perf_counter() - decoding_start
        ) * 1000

        if not is_valid_sentence(transcript):

            raise RuntimeError(
                "Decoder failed to produce a valid GRID sentence."
            )

        words = transcript.split()

        labels = self.position_tokenizer.encode(
            transcript
        )

        word_predictions = []

        for index, position in enumerate(POSITION_NAMES):

            probabilities = torch.softmax(

                position_logits[index][0],

                dim=-1
            )

            predicted_label = int(
                probabilities.argmax().item()
            )

            head_word = (
                self.position_tokenizer
                .id_to_word[position][predicted_label]
            )

            selected_label = labels[index]

            attention_weights = attention[0, index]

            word_predictions.append({

                "position": position,

                "predicted_word": words[index],

                "position_head_word": head_word,

                "selected_word_head_probability": float(

                    probabilities[selected_label].item()
                ),

                "head_max_probability": float(

                    probabilities.max().item()
                ),

                "hybrid_head_agreement": (
                    selected_label == predicted_label
                ),

                "attention_peak_frame": int(

                    attention_weights.argmax().item()
                )
            })

        mean_head_probability = sum(

            item["selected_word_head_probability"]

            for item in word_predictions

        ) / len(word_predictions)

        return {

            "transcript": transcript,

            "word_count": len(words),

            "grammar_valid": True,

            "alternative_predictions": {

                "ctc_greedy": greedy_prediction,

                "grammar_beam": sample[
                    "grammar_prediction"
                ],

                "position_only": sample[
                    "position_prediction"
                ]
            },

            "word_predictions": word_predictions,

            "mean_selected_word_head_probability":
                mean_head_probability,

            "confidence_calibrated": False,

            "model": self.model_information,

            "timing_ms": {

                "tensor_transfer": transfer_ms,

                "model_forward": forward_ms,

                "decoding": decoding_ms,

                "inference_total": (
                    time.perf_counter() - total_start
                ) * 1000
            }
        }
