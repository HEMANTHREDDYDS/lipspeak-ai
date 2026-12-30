# Databricks notebook source
# MAGIC %md
# MAGIC Initialize registration environment

# COMMAND ----------

import json
import mlflow

from pathlib import Path
from mlflow.tracking import MlflowClient

METADATA_DIR = Path(
    "/Volumes/lipspeak/ml/model_artifacts/"
    "mlops_metadata"
)

PACKAGING_METADATA_PATH = (
    METADATA_DIR /
    "pyfunc_packaging_metadata.json"
)

assert PACKAGING_METADATA_PATH.is_file(), (
    "Packaging metadata file not found"
)

packaging_metadata = json.loads(
    PACKAGING_METADATA_PATH.read_text()
)

assert packaging_metadata[
    "pyfunc_model_packaged"
]

assert packaging_metadata[
    "pyfunc_model_verified"
]

assert packaging_metadata[
    "prediction_agreement"
] == 1.0

assert packaging_metadata[
    "reliability_tests_passed"
] == packaging_metadata[
    "reliability_tests_total"
]

MODEL_URI = packaging_metadata["model_uri"]

PACKAGING_RUN_ID = packaging_metadata[
    "packaging_run_id"
]

EXPERIMENT_ID = packaging_metadata[
    "experiment_id"
]

mlflow.set_tracking_uri("databricks")

mlflow.set_registry_uri("databricks-uc")

client = MlflowClient()

print("=" * 60)
print("LIPSPEAK AI - MODEL REGISTRATION")
print("=" * 60)

print("MLflow version:", mlflow.__version__)
print("Model URI:", MODEL_URI)
print("Packaging run ID:", PACKAGING_RUN_ID)
print("Registry URI:", mlflow.get_registry_uri())

print("\nRegistration environment: PASSED")

# COMMAND ----------

CATALOG_NAME = "lipspeak"

SCHEMA_NAME = "ml"

MODEL_NAME = (
    "lipspeak_visual_speech_recognition"
)

REGISTERED_MODEL_NAME = (
    f"{CATALOG_NAME}."
    f"{SCHEMA_NAME}."
    f"{MODEL_NAME}"
)

display(
    spark.sql("SHOW CATALOGS")
)

display(
    spark.sql(
        "SHOW SCHEMAS IN lipspeak"
    )
)

print(
    "Registered model name:",
    REGISTERED_MODEL_NAME
)

print("\nUnity Catalog inspection completed")

# COMMAND ----------

model_info = mlflow.models.get_model_info(
    MODEL_URI
)

model_signature = model_info.signature

assert model_signature is not None, (
    "Model signature is missing"
)

assert model_signature.inputs is not None

assert model_signature.outputs is not None

print("=" * 60)
print("PACKAGED MODEL SIGNATURE")
print("=" * 60)

print(model_signature)

print("\nModel signature verification: PASSED")

# COMMAND ----------

registered_version = mlflow.register_model(

    model_uri=MODEL_URI,

    name=REGISTERED_MODEL_NAME,

    await_registration_for=300
)

MODEL_VERSION = str(
    registered_version.version
)

print("=" * 60)
print("MODEL REGISTRATION RESULT")
print("=" * 60)

print("Model name:", registered_version.name)

print("Registry version:", MODEL_VERSION)

print("Status:", registered_version.status)

print("\nModel registration request completed")

# COMMAND ----------

registered_model = client.get_registered_model(
    REGISTERED_MODEL_NAME
)

version_info = client.get_model_version(

    name=REGISTERED_MODEL_NAME,

    version=MODEL_VERSION
)

assert version_info.status == "READY"

assert version_info.name == (
    REGISTERED_MODEL_NAME
)

assert str(version_info.version) == (
    MODEL_VERSION
)

VERSIONED_MODEL_URI = (

    f"models:/{REGISTERED_MODEL_NAME}/"
    f"{MODEL_VERSION}"
)

print("=" * 60)
print("REGISTERED MODEL VERIFICATION")
print("=" * 60)

print("Name:", registered_model.name)

print("Version:", version_info.version)

print("Status:", version_info.status)

print("Source:", version_info.source)

print("Versioned URI:", VERSIONED_MODEL_URI)

print("\nModel registration verification: PASSED")

# COMMAND ----------

model_description = """
# LipSpeak AI

Visual Speech Recognition using deep learning
and position-aware multi-task learning.

## Architecture

- 3D Convolutional Neural Network
- Bidirectional LSTM
- Position-aware Temporal Attention
- Character-level CTC prediction
- Six position-specific classification heads
- Hybrid CTC-position decoder

## Dataset

GRID Corpus

- Training samples: 19,980
- Validation samples: 1,000
- Held-out test samples: 1,000
- Training speakers: 20

## Held-out test performance

- Word Error Rate: 11.35%
- Character Error Rate: 5.77%
- Word accuracy: 88.65%
- Exact sentence accuracy: 49.50%

## Input

Normalized float32 video tensors with shape:

(N, 1, 75, 64, 128)

Maximum batch size: 16

## Limitations

- Restricted GRID vocabulary of 51 words.
- Designed for six-word GRID sentences.
- Not general-purpose open-vocabulary lip reading.
- Raw video preprocessing is performed separately.
- Held-out evaluation covers one unseen speaker.
- Not validated for unrestricted real-world deployment.
"""

client.update_registered_model(

    name=REGISTERED_MODEL_NAME,

    description=model_description
)

print("Model description updated successfully")

# COMMAND ----------

version_tags = {

    "project": "LipSpeak AI",

    "model_version": "3.0.0",

    "architecture": "LipSpeakNetV3",

    "framework": "PyTorch",

    "task": "visual_speech_recognition",

    "dataset": "GRID",

    "checkpoint_epoch": "7",

    "checkpoint_sha256":
        packaging_metadata["checkpoint_sha256"],

    "test_wer": "0.1135",

    "test_cer": "0.0577140549",

    "test_sentence_accuracy": "0.495",

    "cross_platform_agreement": "1.0",

    "pyfunc_verified": "true",

    "inference_device": "cpu",

    "deployment_status":
        "registered_pending_inference_test"
}

for key, value in version_tags.items():

    client.set_model_version_tag(

        name=REGISTERED_MODEL_NAME,

        version=MODEL_VERSION,

        key=key,

        value=str(value)
    )

print("Model version tags added:",
      len(version_tags))

print("\nModel tagging: PASSED")

# COMMAND ----------

MODEL_ALIAS = "champion"

client.set_registered_model_alias(

    name=REGISTERED_MODEL_NAME,

    alias=MODEL_ALIAS,

    version=MODEL_VERSION
)

alias_version = (
    client.get_model_version_by_alias(

        name=REGISTERED_MODEL_NAME,

        alias=MODEL_ALIAS
    )
)

assert str(alias_version.version) == (
    MODEL_VERSION
)

ALIAS_MODEL_URI = (

    f"models:/{REGISTERED_MODEL_NAME}"
    f"@{MODEL_ALIAS}"
)

print("=" * 60)
print("MODEL ALIAS CONFIGURATION")
print("=" * 60)

print("Alias:", MODEL_ALIAS)

print("Assigned version:", alias_version.version)

print("Alias URI:", ALIAS_MODEL_URI)

print("\nModel alias verification: PASSED")

# COMMAND ----------

from datetime import datetime, timezone

registration_metadata = {

    "project": "LipSpeak AI",

    "model_name": "LipSpeakNetV3",

    "internal_model_version": "3.0.0",

    "registered_model_name":
        REGISTERED_MODEL_NAME,

    "registry_version": MODEL_VERSION,

    "registry_status": version_info.status,

    "model_alias": MODEL_ALIAS,

    "versioned_model_uri":
        VERSIONED_MODEL_URI,

    "alias_model_uri":
        ALIAS_MODEL_URI,

    "source_model_uri": MODEL_URI,

    "experiment_id": EXPERIMENT_ID,

    "packaging_run_id": PACKAGING_RUN_ID,

    "checkpoint_epoch":
        packaging_metadata["checkpoint_epoch"],

    "checkpoint_sha256":
        packaging_metadata["checkpoint_sha256"],

    "model_signature_verified": True,

    "pyfunc_model_verified": True,

    "model_registered": True,

    "alias_configured": True,

    "registered_model_inference_tested": False,

    "model_weights_updated": False,

    "created_at_utc":
        datetime.now(timezone.utc).isoformat()
}

REGISTRATION_METADATA_PATH = (

    METADATA_DIR /
    "model_registration_metadata.json"
)

REGISTRATION_METADATA_PATH.write_text(

    json.dumps(

        registration_metadata,

        indent=4,

        allow_nan=False
    )
)

print("=" * 60)
print("MODEL REGISTRATION SUMMARY")
print("=" * 60)

print(json.dumps(

    registration_metadata,

    indent=4
))

print(
    "\nMetadata saved:",
    REGISTRATION_METADATA_PATH
)

# COMMAND ----------

client.log_artifact(

    PACKAGING_RUN_ID,

    str(REGISTRATION_METADATA_PATH),

    artifact_path="registration"
)

client.set_tag(

    PACKAGING_RUN_ID,

    "model_registered",

    "true"
)

client.set_tag(

    PACKAGING_RUN_ID,

    "registered_model_name",

    REGISTERED_MODEL_NAME
)

client.set_tag(

    PACKAGING_RUN_ID,

    "registry_version",

    MODEL_VERSION
)

client.set_tag(

    PACKAGING_RUN_ID,

    "model_alias",

    MODEL_ALIAS
)

print("Registration metadata logged to MLflow")

print("\nPhase 14.11: COMPLETED")

# COMMAND ----------

