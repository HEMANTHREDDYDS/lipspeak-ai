
import json
import shutil
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import torch


OPTIMIZATION_PATH = Path(
    "reports/v3/hybrid_optimization/"
    "n1000/optimization_summary.json"
)

MODEL_DIR = Path("models/final")
CONFIG_DIR = Path("configs/final")
REPORT_DIR = Path("reports/final/validation")


def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def main():

    for directory in [
        MODEL_DIR,
        CONFIG_DIR,
        REPORT_DIR
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    with open(OPTIMIZATION_PATH) as file:

        optimization = json.load(file)

    assert optimization["dataset"] == "validation"
    assert optimization["samples"] == 1000
    assert not optimization["test_dataset_loaded"]

    best = optimization["best_configuration"]

    source_checkpoint = Path(
        best["checkpoint_path"]
    )

    if not source_checkpoint.exists():

        raise FileNotFoundError(
            source_checkpoint
        )

    checkpoint = torch.load(
        source_checkpoint,
        map_location="cpu",
        weights_only=False
    )

    assert checkpoint["epoch"] == best["epoch"]

    final_checkpoint = (
        MODEL_DIR / "lipspeak_v3_final.pt"
    )

    # Export inference-only weights.
    # Optimizer and scheduler states are
    # retained in the original checkpoint.

    inference_checkpoint = {

        "model_name": "LipSpeakNetV3",

        "model_version": "3.0.0",

        "epoch": checkpoint["epoch"],

        "model_config":
            checkpoint["config"]["model"],

        "model_state_dict":
            checkpoint["model_state_dict"]
    }

    torch.save(
        inference_checkpoint,
        final_checkpoint
    )

    shutil.copy2(
        "models/v3/position_tokenizer.json",
        MODEL_DIR / "position_tokenizer.json"
    )

    shutil.copy2(
        "models/v2/tokenizer.json",
        MODEL_DIR / "tokenizer.json"
    )

    decoder_config = {

        "decoder": "hybrid",

        "beam_width": best["beam_width"],

        "candidate_count":
            best["candidate_count"],

        "beta": best["beta"],

        "grammar_constrained": True
    }

    model_config = {

        "project_name": "LipSpeak AI",

        "model_name": "LipSpeakNetV3",

        "model_version": "3.0.0",

        "checkpoint_epoch": best["epoch"],

        "checkpoint_path":
            str(final_checkpoint),

        "architecture":
            checkpoint["config"]["model"],

        "input": {

            "channels": 1,

            "frames": 75,

            "height": 64,

            "width": 128,

            "normalization_mean": 0.5,

            "normalization_std": 0.5
        },

        "decoder": decoder_config,

        "dataset": {

            "name": "GRID Corpus",

            "version": "v3",

            "training_samples": 19980,

            "validation_samples": 1000,

            "training_speakers": 20,

            "validation_speaker": "s5",

            "test_speaker": "s6"
        },

        "validation_metrics": {

            "wer": best["wer"],

            "cer": best["cer"],

            "sentence_accuracy":
                best["sentence_accuracy"],

            "correct_sentences":
                best["correct_sentences"],

            "valid_sentence_rate":
                best["valid_sentence_rate"],

            "processing_ms_per_video":
                best["processing_ms_per_video"]
        },

        "test_evaluation_completed": False,

        "frozen_at_utc":
            datetime.now(timezone.utc).isoformat()
    }

    with open(
        CONFIG_DIR / "model_config.json",
        "w"
    ) as file:

        json.dump(
            model_config,
            file,
            indent=4
        )

    source_predictions = (

        Path(
            "reports/v3/hybrid_optimization/n1000"
        )

        / (
            f"beam{best['beam_width']}"
            f"_candidates{best['candidate_count']}"
        )

        / "position_predictions.csv"
    )

    shutil.copy2(
        source_predictions,
        REPORT_DIR / "validation_predictions.csv"
    )

    shutil.copy2(
        OPTIMIZATION_PATH,
        REPORT_DIR / "optimization_summary.json"
    )

    manifest = {

        "model_version": "3.0.0",

        "checkpoint_epoch": best["epoch"],

        "source_checkpoint":
            str(source_checkpoint),

        "final_checkpoint":
            str(final_checkpoint),

        "checkpoint_size_mb":
            final_checkpoint.stat().st_size
            / (1024 ** 2),

        "sha256":
            calculate_sha256(final_checkpoint),

        "decoder": decoder_config,

        "validation_metrics":
            model_config["validation_metrics"],

        "test_dataset_loaded": False,

        "model_frozen": True
    }

    with open(
        MODEL_DIR / "model_manifest.json",
        "w"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    print("\nFINAL MODEL SUCCESSFULLY FROZEN\n")

    print(
        json.dumps(
            manifest,
            indent=4
        )
    )


if __name__ == "__main__":

    main()
