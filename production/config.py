
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_CONFIG_PATH = (
    PROJECT_ROOT / "configs/final/model_config.json"
)

MODEL_MANIFEST_PATH = (
    PROJECT_ROOT / "models/final/model_manifest.json"
)

FACE_MODEL_PATH = (
    PROJECT_ROOT / "models/pretrained/face_landmarker.task"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "reports/production/predictions"
)

SUPPORTED_EXTENSIONS = {
    ".mp4",
    ".mpg",
    ".mpeg",
    ".avi",
    ".mov",
    ".m4v"
}

MAX_FILE_SIZE_MB = 50
MIN_DURATION_SECONDS = 1.0
MAX_DURATION_SECONDS = 5.0

MIN_VIDEO_WIDTH = 64
MIN_VIDEO_HEIGHT = 64

MAX_VIDEO_WIDTH = 1920
MAX_VIDEO_HEIGHT = 1080

MAX_DECODED_FRAMES = 180
MAX_DECODED_BYTES = 256 * 1024 * 1024

EXPECTED_ROI_SHAPE = (75, 64, 128, 1)
EXPECTED_INPUT_SHAPE = (1, 1, 75, 64, 128)

MIN_DETECTION_RATE = 0.80

POSITION_NAMES = (
    "command",
    "colour",
    "preposition",
    "letter",
    "digit",
    "adverb"
)


def read_json(path):

    with open(path, encoding="utf-8") as file:

        return json.load(file)


def load_model_config():

    return read_json(MODEL_CONFIG_PATH)


def load_model_manifest():

    return read_json(MODEL_MANIFEST_PATH)
