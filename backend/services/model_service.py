import logging
import threading

import torch

from backend.config import MODEL_DEVICE

from production.predictor import LipSpeakPredictor


logger = logging.getLogger(__name__)


class ModelService:

    def __init__(self):

        self.predictor = None

        self.lock = threading.RLock()

    @property
    def is_ready(self):

        return self.predictor is not None

    def load(self):

        with self.lock:

            if self.predictor is not None:

                return

            logger.info(
                "Loading LipSpeak V3 model..."
            )

            torch.set_num_threads(2)

            self.predictor = LipSpeakPredictor(
                device=MODEL_DEVICE
            )

            logger.info(
                "LipSpeak model loaded successfully"
            )

    def get_model_info(self):

        with self.lock:

            if not self.is_ready:

                raise RuntimeError(
                    "Model is not loaded"
                )

            engine = self.predictor.engine

            return {

                "model_name": "LipSpeakNetV3",

                "model_version": "3.0.0",

                "device": str(engine.device),

                "checkpoint_epoch": 7,

                "parameters": sum(
                    p.numel()
                    for p in engine.model.parameters()
                ),

                "architecture": [
                    "3D CNN",
                    "Bidirectional LSTM",
                    "Position Temporal Attention",
                    "Multi-Task Learning"
                ],

                "decoder": {

                    "type": "Hybrid CTC + Position",

                    "beam_width": 5,

                    "candidate_count": 8,

                    "beta": 3.0
                },

                "input_shape": [
                    1, 1, 75, 64, 128
                ],

                "vocabulary_size": 51,

                "sentence_structure":
                    "GRID six-word grammar",

                "confidence_calibrated": False
            }

    def predict(self, video_path):

        with self.lock:

            if not self.is_ready:

                raise RuntimeError(
                    "Model is not loaded"
                )

            return self.predictor.predict(
                video_path
            )

    def close(self):

        with self.lock:

            if self.predictor is not None:

                self.predictor.close()

                self.predictor = None

                logger.info(
                    "LipSpeak model service closed"
                )


model_service = ModelService()