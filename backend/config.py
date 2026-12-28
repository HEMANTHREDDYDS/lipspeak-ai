import os
from pathlib import Path

from production.config import (
    SUPPORTED_EXTENSIONS,
    MAX_FILE_SIZE_MB,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

APP_NAME = "LipSpeak AI API"

API_VERSION = "1.0.0"

MODEL_VERSION = "3.0.0"

MODEL_DEVICE = os.getenv(
    "LIPSPEAK_DEVICE", "auto"
)

MAX_UPLOAD_BYTES = (
    MAX_FILE_SIZE_MB * 1024 * 1024
)

UPLOAD_CHUNK_SIZE = 1024 * 1024

UPLOAD_DIR = (
    PROJECT_ROOT / "data" / "api_uploads"
)

UPLOAD_DIR.mkdir(
    parents=True,
    exist_ok=True
)

ALLOWED_EXTENSIONS = set(
    SUPPORTED_EXTENSIONS
)

APP_DESCRIPTION = """
LipSpeak AI Visual Speech Recognition API.

Predicts speech from silent video using a frozen
position-aware multi-task deep learning model.

Supported vocabulary: GRID Corpus.
The model supports restricted six-word sentences,
not unrestricted conversational speech.
"""