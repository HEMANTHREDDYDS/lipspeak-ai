# Databricks notebook source
import importlib.util

required_packages = [
    "torch",
    "numpy",
    "pandas",
    "mlflow",
    "jiwer",
    "cloudpickle"
]

missing_packages = []

for package in required_packages:

    available = (
        importlib.util.find_spec(package)
        is not None
    )

    print(
        package,
        ":",
        "AVAILABLE" if available else "MISSING"
    )

    if not available:
        missing_packages.append(package)

print("\nMissing packages:", missing_packages)

# COMMAND ----------

# MAGIC %pip install torch --index-url https://download.pytorch.org/whl/cpu

# COMMAND ----------

# MAGIC %pip install jiwer

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import time
import hashlib
import mlflow
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from mlflow.tracking import MlflowClient

METADATA_DIR = Path(
    "/Volumes/lipspeak/ml/model_artifacts/"
    "mlops_metadata"
)

REGISTRATION_METADATA_PATH = (
    METADATA_DIR /
    "model_registration_metadata.json"
)

VALIDATION_PATH = Path(
    "/Volumes/lipspeak/bronze/inference_files"
)

assert REGISTRATION_METADATA_PATH.is_file()

registration_metadata = json.loads(
    REGISTRATION_METADATA_PATH.read_text()
)

assert registration_metadata["model_registered"]

assert registration_metadata["alias_configured"]

REGISTERED_MODEL_NAME = registration_metadata[
    "registered_model_name"
]

MODEL_VERSION = registration_metadata[
    "registry_version"
]

MODEL_ALIAS = registration_metadata[
    "model_alias"
]

VERSIONED_MODEL_URI = registration_metadata[
    "versioned_model_uri"
]

ALIAS_MODEL_URI = registration_metadata[
    "alias_model_uri"
]

EXPERIMENT_ID = registration_metadata[
    "experiment_id"
]

PACKAGING_RUN_ID = registration_metadata[
    "packaging_run_id"
]

mlflow.set_tracking_uri("databricks")

mlflow.set_registry_uri("databricks-uc")

client = MlflowClient()

torch.set_num_threads(2)

print("=" * 60)
print("REGISTERED MODEL INFERENCE TESTING")
print("=" * 60)

print("Model:", REGISTERED_MODEL_NAME)

print("Version:", MODEL_VERSION)

print("Alias:", MODEL_ALIAS)

print("Versioned URI:", VERSIONED_MODEL_URI)

print("Alias URI:", ALIAS_MODEL_URI)

print("\nEnvironment initialization: PASSED")

# COMMAND ----------

version_info = client.get_model_version(

    name=REGISTERED_MODEL_NAME,

    version=MODEL_VERSION
)

alias_info = client.get_model_version_by_alias(

    name=REGISTERED_MODEL_NAME,

    alias=MODEL_ALIAS
)

assert version_info.status == "READY"

assert str(alias_info.version) == MODEL_VERSION

expected_hash = registration_metadata[
    "checkpoint_sha256"
]

assert version_info.tags.get(
    "checkpoint_sha256"
) == expected_hash

print("=" * 60)
print("REGISTRY VERIFICATION")
print("=" * 60)

print("Registry status:", version_info.status)

print("Registered version:", version_info.version)

print("Champion version:", alias_info.version)

print("Checkpoint tag:", expected_hash)

print("\nRegistry verification: PASSED")

# COMMAND ----------

TENSOR_PATH = (
    VALIDATION_PATH /
    "validation_tensors.npz"
)

VALIDATION_METADATA_PATH = (
    VALIDATION_PATH /
    "validation_metadata.csv"
)

EXPORT_SUMMARY_PATH = (
    VALIDATION_PATH /
    "validation_export_summary.json"
)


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
    EXPORT_SUMMARY_PATH.read_text()
)

assert calculate_sha256(TENSOR_PATH) == (
    export_summary["tensor_sha256"]
)

assert calculate_sha256(
    VALIDATION_METADATA_PATH
) == export_summary["metadata_sha256"]

with np.load(
    TENSOR_PATH,
    allow_pickle=False
) as archive:

    validation_tensors = archive["tensors"]

validation_metadata = pd.read_csv(
    VALIDATION_METADATA_PATH
)

assert validation_tensors.shape == (
    10, 1, 75, 64, 128
)

assert validation_tensors.dtype == np.float32

assert np.isfinite(validation_tensors).all()

assert len(validation_metadata) == 10

assert validation_metadata[
    "sample_index"
].tolist() == list(range(10))

assert set(
    validation_metadata["speaker_id"]
) == {"s5"}

input_example = validation_tensors[0:1].copy()

expected_prediction = validation_metadata.iloc[0][
    "local_prediction"
]

print("Validation samples:", len(validation_metadata))

print("Tensor shape:", validation_tensors.shape)

print("Tensor dtype:", validation_tensors.dtype)

print("Expected first prediction:", expected_prediction)

display(validation_metadata)

print("\nValidation data verification: PASSED")

# COMMAND ----------

start = time.perf_counter()

versioned_model = mlflow.pyfunc.load_model(
    VERSIONED_MODEL_URI
)

versioned_load_ms = (
    time.perf_counter() - start
) * 1000

print("=" * 60)
print("VERSIONED MODEL LOADING")
print("=" * 60)

print("Model URI:", VERSIONED_MODEL_URI)

print(
    "Loading time:",
    round(versioned_load_ms, 2),
    "ms"
)

versioned_sample = versioned_model.predict(
    input_example
)

display(versioned_sample)

assert versioned_sample.iloc[0][
    "transcript"
] == expected_prediction

print("\nVersioned model inference: PASSED")

# COMMAND ----------

start = time.perf_counter()

champion_model = mlflow.pyfunc.load_model(
    ALIAS_MODEL_URI
)

champion_load_ms = (
    time.perf_counter() - start
) * 1000

champion_sample = champion_model.predict(
    input_example
)

display(champion_sample)

assert champion_sample.iloc[0][
    "transcript"
] == expected_prediction

assert champion_sample.iloc[0][
    "transcript"
] == versioned_sample.iloc[0][
    "transcript"
]

print("=" * 60)
print("CHAMPION MODEL LOADING")
print("=" * 60)

print("Alias URI:", ALIAS_MODEL_URI)

print(
    "Loading time:",
    round(champion_load_ms, 2),
    "ms"
)

print("Expected:", expected_prediction)

print(
    "Predicted:",
    champion_sample.iloc[0]["transcript"]
)

print("\nChampion model inference: PASSED")

# COMMAND ----------

model = mlflow.pyfunc.load_model(
    "models:/lipspeak.ml."
    "lipspeak_visual_speech_recognition@champion"
)

predictions = model.predict(input_example)

# COMMAND ----------

# Warm up both model instances.

versioned_model.predict(input_example)

champion_model.predict(input_example)


# Versioned model inference.

start = time.perf_counter()

versioned_predictions = versioned_model.predict(
    validation_tensors
)

versioned_batch_ms = (
    time.perf_counter() - start
) * 1000


# Champion model inference.

start = time.perf_counter()

champion_predictions = champion_model.predict(
    validation_tensors
)

champion_batch_ms = (
    time.perf_counter() - start
) * 1000


assert len(versioned_predictions) == 10

assert len(champion_predictions) == 10

assert versioned_predictions[
    "sample_index"
].tolist() == list(range(10))

assert champion_predictions[
    "sample_index"
].tolist() == list(range(10))

print("Versioned model predictions:")

display(versioned_predictions)

print("Champion model predictions:")

display(champion_predictions)

print(
    "Versioned batch latency:",
    round(versioned_batch_ms, 2),
    "ms"
)

print(
    "Champion batch latency:",
    round(champion_batch_ms, 2),
    "ms"
)

print("\nRegistered model batch inference: PASSED")

# COMMAND ----------

comparison = validation_metadata[[
    "sample_index",
    "speaker_id",
    "video_id",
    "actual",
    "local_prediction"
]].copy()

versioned_results = versioned_predictions[[
    "sample_index",
    "transcript",
    "grammar_valid",
    "inference_ms"
]].rename(columns={

    "transcript": "versioned_prediction",

    "grammar_valid": "versioned_grammar_valid",

    "inference_ms": "versioned_inference_ms"
})

champion_results = champion_predictions[[
    "sample_index",
    "transcript",
    "grammar_valid",
    "inference_ms"
]].rename(columns={

    "transcript": "champion_prediction",

    "grammar_valid": "champion_grammar_valid",

    "inference_ms": "champion_inference_ms"
})

comparison = comparison.merge(

    versioned_results,

    on="sample_index",

    validate="one_to_one"
)

comparison = comparison.merge(

    champion_results,

    on="sample_index",

    validate="one_to_one"
)

assert len(comparison) == 10

comparison["local_versioned_match"] = (

    comparison["local_prediction"]

    == comparison["versioned_prediction"]
)

comparison["local_champion_match"] = (

    comparison["local_prediction"]

    == comparison["champion_prediction"]
)

comparison["versioned_champion_match"] = (

    comparison["versioned_prediction"]

    == comparison["champion_prediction"]
)

comparison["sentence_correct"] = (

    comparison["actual"]

    == comparison["champion_prediction"]
)

local_versioned_agreement = float(

    comparison["local_versioned_match"].mean()
)

local_champion_agreement = float(

    comparison["local_champion_match"].mean()
)

versioned_champion_agreement = float(

    comparison["versioned_champion_match"].mean()
)

display(comparison)

print("=" * 60)
print("THREE-WAY PREDICTION PARITY")
print("=" * 60)

print(
    "Local vs Versioned:",
    local_versioned_agreement
)

print(
    "Local vs Champion:",
    local_champion_agreement
)

print(
    "Versioned vs Champion:",
    versioned_champion_agreement
)

assert local_versioned_agreement == 1.0

assert local_champion_agreement == 1.0

assert versioned_champion_agreement == 1.0

assert comparison[
    "versioned_grammar_valid"
].all()

assert comparison[
    "champion_grammar_valid"
].all()

print("\nThree-way prediction parity: PASSED")

# COMMAND ----------

from jiwer import wer, cer


def calculate_metrics(references, predictions):

    references = [
        " ".join(str(text).lower().split())
        for text in references
    ]

    predictions = [
        " ".join(str(text).lower().split())
        for text in predictions
    ]

    return {

        "wer": float(
            wer(references, predictions)
        ),

        "cer": float(
            cer(references, predictions)
        ),

        "sentence_accuracy": float(
            np.mean([
                actual == predicted
                for actual, predicted in zip(
                    references,
                    predictions
                )
            ])
        )
    }


references = comparison["actual"].tolist()

local_metrics = calculate_metrics(

    references,

    comparison["local_prediction"].tolist()
)

versioned_metrics = calculate_metrics(

    references,

    comparison["versioned_prediction"].tolist()
)

champion_metrics = calculate_metrics(

    references,

    comparison["champion_prediction"].tolist()
)

metrics_comparison = pd.DataFrame([

    {
        "model": "Local CPU",
        **local_metrics
    },

    {
        "model": "Registered Version 1",
        **versioned_metrics
    },

    {
        "model": "Champion Alias",
        **champion_metrics
    }
])

display(metrics_comparison)

assert local_metrics == versioned_metrics

assert local_metrics == champion_metrics

inference_summary = {

    "model_name": REGISTERED_MODEL_NAME,

    "registry_version": MODEL_VERSION,

    "model_alias": MODEL_ALIAS,

    "samples": len(comparison),

    "local_metrics": local_metrics,

    "versioned_metrics": versioned_metrics,

    "champion_metrics": champion_metrics,

    "local_versioned_agreement":
        local_versioned_agreement,

    "local_champion_agreement":
        local_champion_agreement,

    "versioned_champion_agreement":
        versioned_champion_agreement,

    "grammar_valid_rate": float(

        comparison[
            "champion_grammar_valid"
        ].mean()
    ),

    "versioned_model_load_ms":
        float(versioned_load_ms),

    "champion_model_load_ms":
        float(champion_load_ms),

    "versioned_mean_inference_ms": float(

        comparison[
            "versioned_inference_ms"
        ].mean()
    ),

    "champion_mean_inference_ms": float(

        comparison[
            "champion_inference_ms"
        ].mean()
    ),

    "champion_p95_inference_ms": float(

        comparison[
            "champion_inference_ms"
        ].quantile(0.95)
    ),

    "versioned_batch_wall_ms":
        float(versioned_batch_ms),

    "champion_batch_wall_ms":
        float(champion_batch_ms),

    "champion_throughput_videos_per_second":
        float(
            len(comparison) /
            (champion_batch_ms / 1000)
        ),

    "raw_video_preprocessing_included": False,

    "network_serving_latency_included": False,

    "test_dataset_loaded": False,

    "model_weights_updated": False,

    "prediction_parity_passed": True
}

print("=" * 60)
print("REGISTERED MODEL INFERENCE SUMMARY")
print("=" * 60)

print(json.dumps(
    inference_summary,
    indent=4
))

# COMMAND ----------

repeat_records = []

REPEAT_COUNT = 5

for index in range(REPEAT_COUNT):

    start = time.perf_counter()

    result = champion_model.predict(
        input_example
    )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    prediction = result.iloc[0]["transcript"]

    repeat_records.append({

        "iteration": index + 1,

        "prediction": prediction,

        "expected_prediction":
            expected_prediction,

        "prediction_match":
            prediction == expected_prediction,

        "wall_latency_ms":
            float(elapsed_ms)
    })

repeat_results = pd.DataFrame(
    repeat_records
)

display(repeat_results)

assert repeat_results[
    "prediction_match"
].all()

repeat_summary = {

    "total_requests": REPEAT_COUNT,

    "matching_requests": int(

        repeat_results[
            "prediction_match"
        ].sum()
    ),

    "prediction_consistency": float(

        repeat_results[
            "prediction_match"
        ].mean()
    ),

    "mean_wall_latency_ms": float(

        repeat_results[
            "wall_latency_ms"
        ].mean()
    ),

    "repeated_inference_passed": True
}

print(json.dumps(
    repeat_summary,
    indent=4
))

print("\nRepeated inference consistency: PASSED")

# COMMAND ----------

invalid_inputs = {

    "incorrect_dimensions":

        np.zeros(
            (1, 75, 64, 128),
            dtype=np.float32
        ),

    "incorrect_height":

        np.zeros(
            (1, 1, 75, 32, 128),
            dtype=np.float32
        ),

    "nan_values":

        np.full(
            (1, 1, 75, 64, 128),
            np.nan,
            dtype=np.float32
        ),

    "infinite_values":

        np.full(
            (1, 1, 75, 64, 128),
            np.inf,
            dtype=np.float32
        ),

    "invalid_normalization":

        np.full(
            (1, 1, 75, 64, 128),
            5.0,
            dtype=np.float32
        ),

    "incorrect_dtype":

        np.zeros(
            (1, 1, 75, 64, 128),
            dtype=np.float64
        ),

    "empty_batch":

        np.zeros(
            (0, 1, 75, 64, 128),
            dtype=np.float32
        ),

    "excessive_batch_size":

        np.zeros(
            (17, 1, 75, 64, 128),
            dtype=np.float32
        )
}

reliability_records = []

for test_name, invalid_input in invalid_inputs.items():

    try:

        champion_model.predict(
            invalid_input
        )

        passed = False

        message = "Invalid input accepted"

    except Exception as error:

        passed = True

        message = (
            f"{type(error).__name__}: {error}"
        )

    reliability_records.append({

        "test": test_name,

        "passed": passed,

        "message": message
    })

    print(

        test_name,

        ":",

        "PASSED" if passed else "FAILED"
    )


# Recovery after invalid requests.

recovery_result = champion_model.predict(
    input_example
)

recovery_passed = (

    recovery_result.iloc[0]["transcript"]

    == expected_prediction
)

reliability_records.append({

    "test": "recovery_after_invalid_requests",

    "passed": recovery_passed,

    "message": "Valid inference after invalid inputs"
})

reliability_results = pd.DataFrame(
    reliability_records
)

display(reliability_results)

reliability_summary = {

    "total_tests": len(reliability_results),

    "passed_tests": int(

        reliability_results["passed"].sum()
    ),

    "failed_tests": int(

        (~reliability_results["passed"]).sum()
    ),

    "reliability_passed": bool(

        reliability_results["passed"].all()
    )
}

print(json.dumps(
    reliability_summary,
    indent=4
))

assert reliability_summary[
    "reliability_passed"
]

print("\nRegistered model reliability: PASSED")

# COMMAND ----------

from datetime import datetime, timezone

REPORT_PATH = Path(

    "/Volumes/lipspeak/bronze/evaluation_reports/"
    "registered_model_validation"
)

REPORT_PATH.mkdir(
    parents=True,
    exist_ok=True
)

comparison.to_csv(

    REPORT_PATH /
    "registered_model_predictions.csv",

    index=False
)

metrics_comparison.to_csv(

    REPORT_PATH /
    "registered_model_metrics.csv",

    index=False
)

repeat_results.to_csv(

    REPORT_PATH /
    "repeated_inference_results.csv",

    index=False
)

reliability_results.to_csv(

    REPORT_PATH /
    "registered_model_reliability.csv",

    index=False
)

reports = {

    "registered_model_inference_summary.json":
        inference_summary,

    "repeated_inference_summary.json":
        repeat_summary,

    "registered_model_reliability_summary.json":
        reliability_summary
}

for filename, report in reports.items():

    output_path = REPORT_PATH / filename

    output_path.write_text(

        json.dumps(

            report,

            indent=4,

            allow_nan=False
        )
    )

    print("Saved:", output_path.name)

print("\nAll registered model reports saved")

display(
    dbutils.fs.ls(str(REPORT_PATH))
)

# COMMAND ----------

RUN_NAME = (
    "LipSpeakNetV3-Registered-Model-Validation"
)

with mlflow.start_run(

    experiment_id=EXPERIMENT_ID,

    run_name=RUN_NAME

) as run:

    VALIDATION_RUN_ID = run.info.run_id

    mlflow.set_tags({

        "project": "LipSpeak AI",

        "stage": "registered_model_validation",

        "registered_model_name":
            REGISTERED_MODEL_NAME,

        "registry_version":
            MODEL_VERSION,

        "model_alias":
            MODEL_ALIAS,

        "source_packaging_run_id":
            PACKAGING_RUN_ID,

        "model_frozen": "true",

        "validation_passed": "true"
    })

    mlflow.log_params({

        "registry_version": MODEL_VERSION,

        "model_alias": MODEL_ALIAS,

        "validation_samples": len(comparison),

        "checkpoint_sha256": expected_hash,

        "inference_device": "cpu"
    })

    mlflow.log_metrics({

        "local_versioned_agreement":
            local_versioned_agreement,

        "local_champion_agreement":
            local_champion_agreement,

        "versioned_champion_agreement":
            versioned_champion_agreement,

        "registered_model_wer":
            champion_metrics["wer"],

        "registered_model_cer":
            champion_metrics["cer"],

        "registered_model_sentence_accuracy":
            champion_metrics["sentence_accuracy"],

        "champion_mean_inference_ms":
            inference_summary[
                "champion_mean_inference_ms"
            ],

        "champion_p95_inference_ms":
            inference_summary[
                "champion_p95_inference_ms"
            ],

        "prediction_consistency":
            repeat_summary[
                "prediction_consistency"
            ],

        "reliability_tests_passed":
            reliability_summary[
                "passed_tests"
            ]
    })

    mlflow.log_artifacts(

        str(REPORT_PATH),

        artifact_path="registered_model_validation"
    )

print("=" * 60)
print("REGISTERED MODEL VALIDATION RUN")
print("=" * 60)

print("Run ID:", VALIDATION_RUN_ID)

print("\nMLflow validation logging: PASSED")

# COMMAND ----------

validation_tags = {

    "registered_model_inference_tested":
        "true",

    "registered_model_validation_passed":
        "true",

    "registered_model_validation_run_id":
        VALIDATION_RUN_ID,

    "registered_prediction_agreement":
        str(local_champion_agreement),

    "registered_reliability_passed":
        str(
            reliability_summary[
                "reliability_passed"
            ]
        ).lower(),

    "deployment_status":
        "registry_validation_passed"
}

for key, value in validation_tags.items():

    client.set_model_version_tag(

        name=REGISTERED_MODEL_NAME,

        version=MODEL_VERSION,

        key=key,

        value=value
    )

updated_version = client.get_model_version(

    name=REGISTERED_MODEL_NAME,

    version=MODEL_VERSION
)

assert updated_version.tags.get(

    "registered_model_validation_passed"

) == "true"

print("Model version tags updated")

print(
    "Deployment status:",
    updated_version.tags[
        "deployment_status"
    ]
)

print("\nRegistry status update: PASSED")

# COMMAND ----------

validation_metadata_output = {

    "project": "LipSpeak AI",

    "model_name": "LipSpeakNetV3",

    "internal_model_version": "3.0.0",

    "registered_model_name":
        REGISTERED_MODEL_NAME,

    "registry_version": MODEL_VERSION,

    "model_alias": MODEL_ALIAS,

    "versioned_model_uri":
        VERSIONED_MODEL_URI,

    "alias_model_uri":
        ALIAS_MODEL_URI,

    "experiment_id":
        EXPERIMENT_ID,

    "packaging_run_id":
        PACKAGING_RUN_ID,

    "validation_run_id":
        VALIDATION_RUN_ID,

    "checkpoint_sha256":
        expected_hash,

    "validation_samples":
        len(comparison),

    "local_versioned_agreement":
        local_versioned_agreement,

    "local_champion_agreement":
        local_champion_agreement,

    "versioned_champion_agreement":
        versioned_champion_agreement,

    "registered_model_wer":
        champion_metrics["wer"],

    "registered_model_cer":
        champion_metrics["cer"],

    "registered_model_sentence_accuracy":
        champion_metrics["sentence_accuracy"],

    "mean_inference_ms":
        inference_summary[
            "champion_mean_inference_ms"
        ],

    "p95_inference_ms":
        inference_summary[
            "champion_p95_inference_ms"
        ],

    "prediction_consistency":
        repeat_summary[
            "prediction_consistency"
        ],

    "reliability_tests_passed":
        reliability_summary[
            "passed_tests"
        ],

    "reliability_tests_total":
        reliability_summary[
            "total_tests"
        ],

    "model_registered": True,

    "registered_model_inference_tested": True,

    "registered_model_validation_passed": True,

    "model_weights_updated": False,

    "test_dataset_loaded": False,

    "serving_endpoint_created": False,

    "created_at_utc":
        datetime.now(timezone.utc).isoformat()
}

OUTPUT_METADATA_PATH = (

    METADATA_DIR /

    "registered_model_validation_metadata.json"
)

OUTPUT_METADATA_PATH.write_text(

    json.dumps(

        validation_metadata_output,

        indent=4,

        allow_nan=False
    )
)

print("=" * 60)
print("FINAL REGISTERED MODEL VALIDATION")
print("=" * 60)

print(json.dumps(

    validation_metadata_output,

    indent=4
))

print("\nMetadata saved:", OUTPUT_METADATA_PATH)

print("\nPhase 14.12: COMPLETED")

# COMMAND ----------

