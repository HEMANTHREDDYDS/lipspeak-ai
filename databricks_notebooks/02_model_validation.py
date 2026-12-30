# Databricks notebook source
# MAGIC %pip install torch --index-url https://download.pytorch.org/whl/cpu

# COMMAND ----------

# MAGIC %md
# MAGIC Configure model paths

# COMMAND ----------

import sys
import json
from pathlib import Path

PACKAGE_PATH = Path(
    "/Volumes/lipspeak/ml/model_artifacts/lipspeak_v3"
)

CONFIG_PATH = (
    PACKAGE_PATH / "configs/final/model_config.json"
)

MANIFEST_PATH = (
    PACKAGE_PATH / "models/final/model_manifest.json"
)

assert PACKAGE_PATH.exists(), "Package not found"
assert CONFIG_PATH.exists(), "Configuration not found"
assert MANIFEST_PATH.exists(), "Manifest not found"

sys.path.insert(0, str(PACKAGE_PATH))

config = json.loads(CONFIG_PATH.read_text())
manifest = json.loads(MANIFEST_PATH.read_text())

print("Package path:", PACKAGE_PATH)
print("Model name:", config["model_name"])
print("Model version:", config["model_version"])
print("Checkpoint epoch:", config["checkpoint_epoch"])

print("Configuration loaded successfully")

# COMMAND ----------

import importlib

packages = [
    "torch",
    "numpy",
    "pandas",
    "mlflow",
    "jiwer"
]

missing = []

for package in packages:

    try:

        module = importlib.import_module(package)

        print(
            package,
            getattr(module, "__version__", "Available")
        )

    except ImportError:

        missing.append(package)

        print(package, "NOT INSTALLED")

print("\nMissing packages:", missing)

# COMMAND ----------

# MAGIC %pip install jiwer

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys
import json
import hashlib
import torch

from pathlib import Path

# 1. Define package paths

PACKAGE_PATH = Path(
    "/Volumes/lipspeak/ml/model_artifacts/lipspeak_v3"
)

CONFIG_PATH = (
    PACKAGE_PATH / "configs/final/model_config.json"
)

MANIFEST_PATH = (
    PACKAGE_PATH / "models/final/model_manifest.json"
)

# 2. Verify files exist

assert PACKAGE_PATH.exists(), "Package not found"
assert CONFIG_PATH.exists(), "Configuration not found"
assert MANIFEST_PATH.exists(), "Manifest not found"

# 3. Configure Python source path

if str(PACKAGE_PATH) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PATH))

# 4. Load configuration and manifest

config = json.loads(CONFIG_PATH.read_text())

manifest = json.loads(MANIFEST_PATH.read_text())

checkpoint_path = (
    PACKAGE_PATH / config["checkpoint_path"]
)

assert checkpoint_path.exists(), "Checkpoint not found"

# 5. Calculate checkpoint SHA-256

def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


actual_hash = calculate_sha256(checkpoint_path)

expected_hash = manifest["sha256"]

# 6. Verify checkpoint integrity

assert actual_hash == expected_hash, "Hash mismatch"

assert manifest["model_frozen"], "Model is not frozen"

# 7. Display results

print("=" * 60)
print("LIPSPEAK AI - CHECKPOINT VERIFICATION")
print("=" * 60)

print("Package path:", PACKAGE_PATH)
print("Model name:", config["model_name"])
print("Model version:", config["model_version"])
print("Checkpoint epoch:", config["checkpoint_epoch"])

print("Checkpoint:", checkpoint_path)
print("Expected SHA-256:", expected_hash)
print("Actual SHA-256:", actual_hash)

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Selected device: CPU")

print("\nCheckpoint integrity: PASSED")
print("Configuration loaded: PASSED")
print("Frozen model verification: PASSED")

# COMMAND ----------

import torch

from lipspeak.model_v3 import LipSpeakNetV3

device = torch.device("cpu")

torch.set_num_threads(2)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

assert checkpoint["epoch"] == config["checkpoint_epoch"]

model = LipSpeakNetV3(
    **checkpoint["model_config"]
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.to(device)
model.eval()
model.requires_grad_(False)

total_parameters = sum(
    p.numel() for p in model.parameters()
)

trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

assert total_parameters == 1460399

print("=" * 50)
print("LIPSPEAK V3 - MODEL LOADING")
print("=" * 50)

print("Model:", config["model_name"])
print("Version:", config["model_version"])
print("Checkpoint epoch:", checkpoint["epoch"])
print("Device:", device)
print("Total parameters:", total_parameters)
print("Trainable parameters:", trainable_parameters)
print("Training mode:", model.training)

print("\nModel loading: PASSED")

# COMMAND ----------

import time

dummy_input = torch.zeros(
    (1, 1, 75, 64, 128),
    dtype=torch.float32,
    device=device
)

with torch.inference_mode():

    start = time.perf_counter()

    outputs = model(dummy_input)

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

assert outputs["ctc_logits"].shape == (
    1, 75, 28
)

assert outputs["attention_weights"].shape == (
    1, 6, 75
)

expected_classes = [4, 4, 4, 25, 10, 4]

position_names = [
    "Command",
    "Colour",
    "Preposition",
    "Letter",
    "Digit",
    "Adverb"
]

print("=" * 50)
print("MODEL FORWARD PASS")
print("=" * 50)

print("Input shape:", dummy_input.shape)

print(
    "CTC output:",
    outputs["ctc_logits"].shape
)

print(
    "Attention weights:",
    outputs["attention_weights"].shape
)

for name, logits, classes in zip(
    position_names,
    outputs["position_logits"],
    expected_classes
):

    assert logits.shape == (1, classes)
    assert torch.isfinite(logits).all()

    print(name, ":", logits.shape)

assert torch.isfinite(
    outputs["ctc_logits"]
).all()

assert torch.isfinite(
    outputs["attention_weights"]
).all()

print(
    "\nForward pass time:",
    round(elapsed_ms, 2),
    "ms"
)

print("Model forward pass: PASSED")

# COMMAND ----------

from lipspeak.hybrid_decoder_v3 import (
    HybridCTCPositionDecoder
)

from lipspeak.decoder import GreedyCTCDecoder

decoder_config = config["decoder"]

hybrid_decoder = HybridCTCPositionDecoder(
    beam_width=decoder_config["beam_width"],
    candidate_count=decoder_config["candidate_count"]
)

greedy_decoder = GreedyCTCDecoder()

beta = decoder_config["beta"]

print("=" * 50)
print("HYBRID DECODER CONFIGURATION")
print("=" * 50)

print("Beam width:", decoder_config["beam_width"])

print(
    "Candidate count:",
    decoder_config["candidate_count"]
)

print("Beta:", beta)

print(
    "Grammar constrained:",
    decoder_config["grammar_constrained"]
)

print("\nHybrid decoder initialization: PASSED")

# COMMAND ----------

from lipspeak.grid_grammar import is_valid_sentence

with torch.inference_mode():

    outputs = model(dummy_input)

    greedy_predictions = greedy_decoder.decode(
        outputs["ctc_logits"]
    )

    hybrid_predictions = hybrid_decoder.decode(
        outputs["ctc_logits"],
        outputs["position_logits"],
        beta=beta
    )

prediction = hybrid_predictions[0]

grammar_valid = is_valid_sentence(prediction)

print("=" * 50)
print("END-TO-END INFERENCE SMOKE TEST")
print("=" * 50)

print("Greedy prediction:", greedy_predictions[0])
print("Hybrid prediction:", prediction)
print("Grammar valid:", grammar_valid)
print("Word count:", len(prediction.split()))

assert grammar_valid
assert len(prediction.split()) == 6

print("\nEnd-to-end inference: PASSED")

# COMMAND ----------

import numpy as np
import pandas as pd
import json
import hashlib

from pathlib import Path

VALIDATION_PATH = Path(
    "/Volumes/lipspeak/bronze/inference_files"
)

TENSOR_PATH = (
    VALIDATION_PATH / "validation_tensors.npz"
)

METADATA_PATH = (
    VALIDATION_PATH / "validation_metadata.csv"
)

SUMMARY_PATH = (
    VALIDATION_PATH / "validation_export_summary.json"
)

for path in [
    TENSOR_PATH,
    METADATA_PATH,
    SUMMARY_PATH
]:
    assert path.is_file(), f"Missing file: {path}"


def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


export_summary = json.loads(
    SUMMARY_PATH.read_text()
)

assert calculate_sha256(TENSOR_PATH) == (
    export_summary["tensor_sha256"]
)

assert calculate_sha256(METADATA_PATH) == (
    export_summary["metadata_sha256"]
)

with np.load(
    TENSOR_PATH,
    allow_pickle=False
) as archive:

    validation_tensors = archive["tensors"]

validation_metadata = pd.read_csv(
    METADATA_PATH
)

assert validation_tensors.shape == (
    10, 1, 75, 64, 128
)

assert validation_tensors.dtype == np.float32

assert np.isfinite(validation_tensors).all()

assert len(validation_metadata) == 10

assert set(
    validation_metadata["speaker_id"]
) == {"s5"}

assert validation_metadata[
    "sample_index"
].tolist() == list(range(10))

print("=" * 50)
print("REAL VALIDATION DATA")
print("=" * 50)

print("Tensor shape:", validation_tensors.shape)
print("Tensor dtype:", validation_tensors.dtype)
print("Minimum value:", validation_tensors.min())
print("Maximum value:", validation_tensors.max())
print("Samples:", len(validation_metadata))

print("\nArtifact integrity: PASSED")
print("Validation tensor loading: PASSED")

display(validation_metadata)

# COMMAND ----------

import sys
import json
import time
import torch

from pathlib import Path

PACKAGE_PATH = Path(
    "/Volumes/lipspeak/ml/model_artifacts/lipspeak_v3"
)

if str(PACKAGE_PATH) not in sys.path:

    sys.path.insert(0, str(PACKAGE_PATH))

from lipspeak.model_v3 import LipSpeakNetV3

from lipspeak.hybrid_decoder_v3 import (
    HybridCTCPositionDecoder
)

from lipspeak.grid_grammar import is_valid_sentence


config = json.loads(

    (
        PACKAGE_PATH /
        "configs/final/model_config.json"
    ).read_text()
)

manifest = json.loads(

    (
        PACKAGE_PATH /
        "models/final/model_manifest.json"
    ).read_text()
)

checkpoint_path = (
    PACKAGE_PATH / config["checkpoint_path"]
)

assert calculate_sha256(checkpoint_path) == (
    manifest["sha256"]
)

device = torch.device("cpu")

torch.set_num_threads(2)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

model = LipSpeakNetV3(
    **checkpoint["model_config"]
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.to(device)
model.eval()
model.requires_grad_(False)

decoder_config = config["decoder"]

hybrid_decoder = HybridCTCPositionDecoder(
    beam_width=decoder_config["beam_width"],
    candidate_count=decoder_config["candidate_count"]
)

beta = decoder_config["beta"]

cloud_records = []

# Warm up model and decoder before benchmarking.

with torch.inference_mode():

    warmup_tensor = torch.from_numpy(
        validation_tensors[0:1]
    ).to(device)

    warmup_outputs = model(warmup_tensor)

    hybrid_decoder.decode(
        warmup_outputs["ctc_logits"],
        warmup_outputs["position_logits"],
        beta=beta
    )

# Perform real inference.

with torch.inference_mode():

    for index, row in validation_metadata.iterrows():

        tensor = torch.from_numpy(
            validation_tensors[index:index + 1]
        ).to(device)

        start = time.perf_counter()

        outputs = model(tensor)

        forward_ms = (
            time.perf_counter() - start
        ) * 1000

        decode_start = time.perf_counter()

        predictions = hybrid_decoder.decode(
            outputs["ctc_logits"],
            outputs["position_logits"],
            beta=beta
        )

        decoding_ms = (
            time.perf_counter() - decode_start
        ) * 1000

        prediction = " ".join(
            predictions[0].lower().split()
        )

        actual = str(row["actual"])

        local_prediction = str(
            row["local_prediction"]
        )

        record = {

            "sample_index": int(index),

            "speaker_id": str(row["speaker_id"]),

            "video_id": str(row["video_id"]),

            "actual": actual,

            "local_prediction": local_prediction,

            "databricks_prediction": prediction,

            "prediction_match":
                prediction == local_prediction,

            "sentence_correct":
                prediction == actual,

            "grammar_valid":
                is_valid_sentence(prediction),

            "forward_ms": forward_ms,

            "decoding_ms": decoding_ms,

            "inference_ms":
                forward_ms + decoding_ms
        }

        cloud_records.append(record)

        print(f"\nSample {index + 1}")
        print("Actual:    ", actual)
        print("Local:     ", local_prediction)
        print("Databricks:", prediction)
        print("Agreement: ", record["prediction_match"])

cloud_results = pd.DataFrame(cloud_records)

display(cloud_results)

# COMMAND ----------

from lipspeak.decoder import calculate_metrics

local_metrics = calculate_metrics(
    cloud_results["actual"].tolist(),
    cloud_results["local_prediction"].tolist()
)

databricks_metrics = calculate_metrics(
    cloud_results["actual"].tolist(),
    cloud_results["databricks_prediction"].tolist()
)

matching_predictions = int(
    cloud_results["prediction_match"].sum()
)

total_samples = len(cloud_results)

agreement = (
    matching_predictions / total_samples
)

summary = {

    "model_name": config["model_name"],

    "model_version": config["model_version"],

    "checkpoint_epoch": config["checkpoint_epoch"],

    "dataset": "validation",

    "samples": total_samples,

    "local_device": "cpu",

    "databricks_device": "cpu",

    "matching_predictions": matching_predictions,

    "different_predictions":
        total_samples - matching_predictions,

    "prediction_agreement": agreement,

    "local_metrics": local_metrics,

    "databricks_metrics": databricks_metrics,

    "grammar_valid_rate": float(
        cloud_results["grammar_valid"].mean()
    ),

    "mean_forward_ms": float(
        cloud_results["forward_ms"].mean()
    ),

    "mean_decoding_ms": float(
        cloud_results["decoding_ms"].mean()
    ),

    "mean_inference_ms": float(
        cloud_results["inference_ms"].mean()
    ),

    "p95_inference_ms": float(
        cloud_results["inference_ms"].quantile(0.95)
    ),

    "checkpoint_integrity_verified": True,

    "model_weights_updated": False,

    "test_dataset_loaded": False,

    "raw_video_preprocessing_included": False,

    "network_latency_included": False,

    "cross_platform_parity_passed":
        agreement == 1.0,

    "evaluation_completed": True
}

print("=" * 60)
print("CROSS-PLATFORM VALIDATION SUMMARY")
print("=" * 60)

print(json.dumps(summary, indent=4))

# COMMAND ----------

OUTPUT_PATH = Path(
    "/Volumes/lipspeak/bronze/evaluation_reports/"
    "cross_platform_validation"
)

OUTPUT_PATH.mkdir(
    parents=True,
    exist_ok=True
)

cloud_results.to_csv(

    OUTPUT_PATH / "cross_platform_predictions.csv",

    index=False
)

(
    OUTPUT_PATH / "cross_platform_summary.json"
).write_text(

    json.dumps(
        summary,
        indent=4,
        allow_nan=False
    )
)

print("Reports saved successfully")
print("Output path:", OUTPUT_PATH)

display(
    dbutils.fs.ls(str(OUTPUT_PATH))
)

# COMMAND ----------

