# Databricks notebook source
# MAGIC %md
# MAGIC Initialize MLflow environment

# COMMAND ----------

import sys
import json
import hashlib
import mlflow
import pandas as pd

from pathlib import Path

PACKAGE_PATH = Path(
    "/Volumes/lipspeak/ml/model_artifacts/lipspeak_v3"
)

REPORT_PATH = Path(
    "/Volumes/lipspeak/bronze/evaluation_reports/"
    "cross_platform_validation"
)

assert PACKAGE_PATH.exists()
assert REPORT_PATH.exists()

if str(PACKAGE_PATH) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PATH))

mlflow.set_tracking_uri("databricks")

mlflow.set_registry_uri("databricks-uc")

print("=" * 60)
print("LIPSPEAK AI - MLFLOW ENVIRONMENT")
print("=" * 60)

print("MLflow version:", mlflow.__version__)
print("Tracking URI:", mlflow.get_tracking_uri())
print("Registry URI:", mlflow.get_registry_uri())

print("\nMLflow initialization: PASSED")

# COMMAND ----------

CONFIG_PATH = (
    PACKAGE_PATH / "configs/final/model_config.json"
)

MANIFEST_PATH = (
    PACKAGE_PATH / "models/final/model_manifest.json"
)

TEST_SUMMARY_PATH = (
    PACKAGE_PATH / "reports/final/test/test_summary.json"
)

PARITY_SUMMARY_PATH = (
    REPORT_PATH / "cross_platform_summary.json"
)

PARITY_PREDICTIONS_PATH = (
    REPORT_PATH / "cross_platform_predictions.csv"
)

required_files = [
    CONFIG_PATH,
    MANIFEST_PATH,
    TEST_SUMMARY_PATH,
    PARITY_SUMMARY_PATH,
    PARITY_PREDICTIONS_PATH
]

for path in required_files:

    assert path.is_file(), f"Missing file: {path}"

    print("Verified:", path.name)


def read_json(path):

    return json.loads(
        path.read_text()
    )


config = read_json(CONFIG_PATH)

manifest = read_json(MANIFEST_PATH)

test_summary = read_json(TEST_SUMMARY_PATH)

parity_summary = read_json(PARITY_SUMMARY_PATH)

parity_predictions = pd.read_csv(
    PARITY_PREDICTIONS_PATH
)

assert manifest["model_frozen"]

assert parity_summary[
    "cross_platform_parity_passed"
]

print("\nModel:", config["model_name"])

print("Version:", config["model_version"])

print("Checkpoint:", config["checkpoint_epoch"])

print("\nAll evaluation reports loaded successfully")

# COMMAND ----------

def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


checkpoint_path = (
    PACKAGE_PATH / config["checkpoint_path"]
)

assert checkpoint_path.is_file()

actual_hash = calculate_sha256(
    checkpoint_path
)

expected_hash = manifest["sha256"]

assert actual_hash == expected_hash

assert manifest["model_frozen"]

print("=" * 60)
print("FROZEN MODEL VERIFICATION")
print("=" * 60)

print("Checkpoint:", checkpoint_path.name)

print(
    "Checkpoint size MB:",
    checkpoint_path.stat().st_size / (1024 ** 2)
)

print("Expected hash:", expected_hash)

print("Actual hash:", actual_hash)

print("\nCheckpoint integrity: PASSED")

# COMMAND ----------

architecture = config["architecture"]

decoder = config["decoder"]

dataset = config["dataset"]

input_config = config["input"]

params = {

    "project_name": "LipSpeak AI",

    "model_name": config["model_name"],

    "model_version": config["model_version"],

    "checkpoint_epoch": config["checkpoint_epoch"],

    "total_parameters": 1460399,

    "architecture_type":
        "3D CNN + BiLSTM + Temporal Attention",

    "learning_type":
        "Multi-task Visual Speech Recognition",

    "vocab_size": architecture["vocab_size"],

    "cnn_channels": str(
        architecture["cnn_channels"]
    ),

    "feature_dim": architecture["feature_dim"],

    "lstm_hidden_size":
        architecture["lstm_hidden_size"],

    "lstm_layers": architecture["lstm_layers"],

    "attention_dim": architecture["attention_dim"],

    "dropout": architecture["dropout"],

    "position_classes": str(
        architecture["position_classes"]
    ),

    "input_channels": input_config["channels"],

    "input_frames": input_config["frames"],

    "input_height": input_config["height"],

    "input_width": input_config["width"],

    "normalization_mean":
        input_config["normalization_mean"],

    "normalization_std":
        input_config["normalization_std"],

    "decoder_type": decoder["decoder"],

    "beam_width": decoder["beam_width"],

    "candidate_count": decoder["candidate_count"],

    "decoder_beta": decoder["beta"],

    "grammar_constrained":
        decoder["grammar_constrained"],

    "dataset_name": dataset["name"],

    "training_samples":
        dataset["training_samples"],

    "validation_samples":
        dataset["validation_samples"],

    "test_samples": 1000,

    "training_speakers":
        dataset["training_speakers"],

    "validation_speaker":
        dataset["validation_speaker"],

    "test_speaker": dataset["test_speaker"],

    "deployment_device": "cpu",

    "model_frozen": True,

    "checkpoint_sha256": actual_hash
}

print("Total parameters to log:", len(params))

display(

    pd.DataFrame(
        list(params.items()),
        columns=["parameter", "value"]
    ).astype(str)

)

# COMMAND ----------

validation_metrics = config["validation_metrics"]

test_metrics = test_summary["test_metrics"]

cloud_metrics = parity_summary[
    "databricks_metrics"
]

local_metrics = parity_summary[
    "local_metrics"
]

metrics = {

    # Full validation dataset

    "validation_wer":
        float(validation_metrics["wer"]),

    "validation_cer":
        float(validation_metrics["cer"]),

    "validation_sentence_accuracy":
        float(validation_metrics["sentence_accuracy"]),

    "validation_word_accuracy":
        1.0 - float(validation_metrics["wer"]),

    # Held-out test dataset

    "test_wer":
        float(test_metrics["wer"]),

    "test_cer":
        float(test_metrics["cer"]),

    "test_sentence_accuracy":
        float(test_metrics["sentence_accuracy"]),

    "test_word_accuracy":
        1.0 - float(test_metrics["wer"]),

    # Cross-platform local evaluation

    "parity_local_wer":
        float(local_metrics["wer"]),

    "parity_local_cer":
        float(local_metrics["cer"]),

    "parity_local_sentence_accuracy":
        float(local_metrics["sentence_accuracy"]),

    # Cross-platform Databricks evaluation

    "parity_cloud_wer":
        float(cloud_metrics["wer"]),

    "parity_cloud_cer":
        float(cloud_metrics["cer"]),

    "parity_cloud_sentence_accuracy":
        float(cloud_metrics["sentence_accuracy"]),

    "cross_platform_agreement":
        float(parity_summary["prediction_agreement"]),

    "cross_platform_samples":
        float(parity_summary["samples"]),

    "cross_platform_matching_predictions":
        float(parity_summary["matching_predictions"]),

    "cross_platform_different_predictions":
        float(parity_summary["different_predictions"]),

    "cloud_grammar_valid_rate":
        float(parity_summary["grammar_valid_rate"]),

    # Deployment performance

    "cloud_mean_forward_ms":
        float(parity_summary["mean_forward_ms"]),

    "cloud_mean_decoding_ms":
        float(parity_summary["mean_decoding_ms"]),

    "cloud_mean_inference_ms":
        float(parity_summary["mean_inference_ms"]),

    "cloud_p95_inference_ms":
        float(parity_summary["p95_inference_ms"])
}

print("Total metrics:", len(metrics))

display(

    pd.DataFrame(
        list(metrics.items()),
        columns=["metric", "value"]
    )

)

# COMMAND ----------

current_user = spark.sql(

    "SELECT current_user() AS username"

).first()["username"]

EXPERIMENT_NAME = (

    f"/Users/{current_user}/LipSpeak-AI-Final-V3"

)

experiment = mlflow.set_experiment(
    EXPERIMENT_NAME
)

EXPERIMENT_ID = experiment.experiment_id

print("=" * 60)
print("MLFLOW EXPERIMENT CREATED")
print("=" * 60)

print("Experiment name:", EXPERIMENT_NAME)

print("Experiment ID:", EXPERIMENT_ID)

print("Artifact location:", experiment.artifact_location)

# COMMAND ----------

# MAGIC %md
# MAGIC LipSpeak-AI-Final-V3

# COMMAND ----------

from datetime import datetime, timezone

RUN_NAME = "LipSpeakNetV3-Frozen-Deployment-Validation"

tags = {

    "project": "LipSpeak AI",

    "model_version": "3.0.0",

    "model_stage": "deployment_validation",

    "framework": "PyTorch",

    "task": "visual_speech_recognition",

    "model_frozen": "true",

    "deployment_platform": "Databricks",

    "deployment_device": "CPU",

    "cross_platform_parity": "passed",

    "retraining_performed": "false",

    "evaluation_scope":
        "GRID restricted vocabulary",

    "created_at_utc":
        datetime.now(timezone.utc).isoformat()
}

with mlflow.start_run(

    experiment_id=EXPERIMENT_ID,

    run_name=RUN_NAME

) as run:

    RUN_ID = run.info.run_id

    mlflow.set_tags(tags)

    mlflow.log_params(params)

    mlflow.log_metrics(metrics)

    # Model configuration and integrity manifest

    mlflow.log_artifact(
        str(CONFIG_PATH),
        artifact_path="configuration"
    )

    mlflow.log_artifact(
        str(MANIFEST_PATH),
        artifact_path="configuration"
    )

    # Official held-out evaluation

    mlflow.log_artifact(
        str(TEST_SUMMARY_PATH),
        artifact_path="evaluation/test"
    )

    # Cross-platform evaluation

    mlflow.log_artifact(
        str(PARITY_SUMMARY_PATH),
        artifact_path="evaluation/cross_platform"
    )

    mlflow.log_artifact(
        str(PARITY_PREDICTIONS_PATH),
        artifact_path="evaluation/cross_platform"
    )

    # Frozen model checkpoint

    mlflow.log_artifact(
        str(checkpoint_path),
        artifact_path="frozen_checkpoint"
    )

    # Tokenizers

    mlflow.log_artifact(

        str(
            PACKAGE_PATH /
            "models/final/tokenizer.json"
        ),

        artifact_path="tokenizers"
    )

    mlflow.log_artifact(

        str(
            PACKAGE_PATH /
            "models/final/position_tokenizer.json"
        ),

        artifact_path="tokenizers"
    )

    print("=" * 60)
    print("MLFLOW RUN COMPLETED")
    print("=" * 60)

    print("Run name:", RUN_NAME)

    print("Run ID:", RUN_ID)

    print("Parameters logged:", len(params))

    print("Metrics logged:", len(metrics))

    print("\nArtifacts logged successfully")

# COMMAND ----------

from mlflow.tracking import MlflowClient

client = MlflowClient()

logged_run = client.get_run(RUN_ID)

logged_params = logged_run.data.params

logged_metrics = logged_run.data.metrics

logged_tags = logged_run.data.tags

assert logged_run.info.status == "FINISHED"

assert len(logged_params) == len(params)

assert set(metrics).issubset(
    logged_metrics.keys()
)

assert logged_metrics[
    "cross_platform_agreement"
] == 1.0

assert logged_params[
    "checkpoint_sha256"
] == actual_hash

print("=" * 60)
print("MLFLOW EXPERIMENT VERIFICATION")
print("=" * 60)

print("Run ID:", RUN_ID)

print("Status:", logged_run.info.status)

print("Parameters:", len(logged_params))

print("Metrics:", len(logged_metrics))

print("Test WER:", logged_metrics["test_wer"])

print(
    "Prediction agreement:",
    logged_metrics["cross_platform_agreement"]
)

print("\nMLflow experiment verification: PASSED")

artifacts = client.list_artifacts(RUN_ID)

for artifact in artifacts:

    print("Artifact:", artifact.path)

# COMMAND ----------

MLOPS_OUTPUT_PATH = Path(

    "/Volumes/lipspeak/ml/model_artifacts/"
    "mlops_metadata"

)

MLOPS_OUTPUT_PATH.mkdir(
    parents=True,
    exist_ok=True
)

experiment_metadata = {

    "project": "LipSpeak AI",

    "model_name": config["model_name"],

    "model_version": config["model_version"],

    "experiment_name": EXPERIMENT_NAME,

    "experiment_id": EXPERIMENT_ID,

    "run_id": RUN_ID,

    "run_name": RUN_NAME,

    "checkpoint_sha256": actual_hash,

    "checkpoint_epoch": config["checkpoint_epoch"],

    "parameters_logged": len(logged_params),

    "metrics_logged": len(logged_metrics),

    "cross_platform_agreement": 1.0,

    "test_wer": metrics["test_wer"],

    "test_cer": metrics["test_cer"],

    "test_sentence_accuracy":
        metrics["test_sentence_accuracy"],

    "experiment_verified": True,

    "pyfunc_model_packaged": False,

    "model_registered": False,

    "created_at_utc":
        datetime.now(timezone.utc).isoformat()
}

metadata_path = (

    MLOPS_OUTPUT_PATH /
    "mlflow_experiment_metadata.json"

)

metadata_path.write_text(

    json.dumps(
        experiment_metadata,
        indent=4,
        allow_nan=False
    )

)

print(json.dumps(experiment_metadata, indent=4))

print("\nMetadata saved:", metadata_path)

print("Phase 14.9: COMPLETED")

# COMMAND ----------

