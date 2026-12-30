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

import sys
import json
import hashlib
import torch
import mlflow
import numpy as np
import pandas as pd

from pathlib import Path

PACKAGE_PATH = Path(
    "/Volumes/lipspeak/ml/model_artifacts/lipspeak_v3"
)

METADATA_PATH = Path(
    "/Volumes/lipspeak/ml/model_artifacts/"
    "mlops_metadata/mlflow_experiment_metadata.json"
)

VALIDATION_PATH = Path(
    "/Volumes/lipspeak/bronze/inference_files"
)

CONFIG_PATH = (
    PACKAGE_PATH / "configs/final/model_config.json"
)

MANIFEST_PATH = (
    PACKAGE_PATH / "models/final/model_manifest.json"
)

for path in [
    PACKAGE_PATH,
    METADATA_PATH,
    VALIDATION_PATH,
    CONFIG_PATH,
    MANIFEST_PATH
]:

    assert path.exists(), f"Missing path: {path}"

if str(PACKAGE_PATH) not in sys.path:

    sys.path.insert(0, str(PACKAGE_PATH))

config = json.loads(CONFIG_PATH.read_text())

manifest = json.loads(MANIFEST_PATH.read_text())

experiment_metadata = json.loads(
    METADATA_PATH.read_text()
)

checkpoint_path = (
    PACKAGE_PATH / config["checkpoint_path"]
)

EXPERIMENT_ID = experiment_metadata["experiment_id"]

PARENT_RUN_ID = experiment_metadata["run_id"]

mlflow.set_tracking_uri("databricks")

mlflow.set_registry_uri("databricks-uc")

torch.set_num_threads(2)

print("=" * 60)
print("LIPSPEAK PYFUNC PACKAGING")
print("=" * 60)

print("MLflow version:", mlflow.__version__)
print("PyTorch version:", torch.__version__)
print("Model:", config["model_name"])
print("Version:", config["model_version"])
print("Experiment ID:", EXPERIMENT_ID)
print("Source run ID:", PARENT_RUN_ID)

print("\nEnvironment initialization: PASSED")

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


actual_hash = calculate_sha256(checkpoint_path)

assert actual_hash == manifest["sha256"]

assert actual_hash == (
    experiment_metadata["checkpoint_sha256"]
)

assert manifest["model_frozen"]

assert experiment_metadata["experiment_verified"]

assert experiment_metadata[
    "cross_platform_agreement"
] == 1.0

print("Checkpoint SHA-256:", actual_hash)
print("Frozen model: True")
print("Experiment verified: True")
print("Cross-platform agreement: 100%")

print("\nModel integrity verification: PASSED")

# COMMAND ----------


import time
import threading

from mlflow.pyfunc import PythonModel


class LipSpeakPyFuncModel(PythonModel):

    def load_context(self, context):

        import json
        import hashlib
        import threading
        import torch

        from pathlib import Path

        from lipspeak.model_v3 import LipSpeakNetV3

        from lipspeak.hybrid_decoder_v3 import (
            HybridCTCPositionDecoder
        )

        from lipspeak.decoder import (
            GreedyCTCDecoder
        )

        from lipspeak.grid_grammar import (
            is_valid_sentence
        )

        self.device = torch.device("cpu")

        self.lock = threading.RLock()

        torch.set_num_threads(2)

        self.config = json.loads(
            Path(
                context.artifacts["model_config"]
            ).read_text()
        )

        self.manifest = json.loads(
            Path(
                context.artifacts["model_manifest"]
            ).read_text()
        )

        checkpoint_path = Path(
            context.artifacts["checkpoint"]
        )

        digest = hashlib.sha256()

        with open(checkpoint_path, "rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):

                digest.update(chunk)

        actual_hash = digest.hexdigest()

        if actual_hash != self.manifest["sha256"]:

            raise RuntimeError(
                "Checkpoint integrity verification failed"
            )

        if not self.manifest["model_frozen"]:

            raise RuntimeError(
                "Checkpoint is not frozen"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        if checkpoint["epoch"] != (
            self.config["checkpoint_epoch"]
        ):

            raise RuntimeError(
                "Checkpoint epoch mismatch"
            )

        if checkpoint["model_config"] != (
            self.config["architecture"]
        ):

            raise RuntimeError(
                "Architecture mismatch"
            )

        self.model = LipSpeakNetV3(
            **checkpoint["model_config"]
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        self.model.to(self.device)

        self.model.eval()

        self.model.requires_grad_(False)

        decoder_config = self.config["decoder"]

        self.hybrid_decoder = (
            HybridCTCPositionDecoder(
                beam_width=decoder_config[
                    "beam_width"
                ],
                candidate_count=decoder_config[
                    "candidate_count"
                ]
            )
        )

        self.greedy_decoder = GreedyCTCDecoder()

        self.beta = decoder_config["beta"]

        self.is_valid_sentence = is_valid_sentence

        self.model_version = self.config[
            "model_version"
        ]

        self.checkpoint_epoch = self.config[
            "checkpoint_epoch"
        ]


    def validate_input(self, model_input):

        import numpy as np

        if not isinstance(model_input, np.ndarray):

            raise TypeError(
                "Input must be a NumPy array"
            )

        if model_input.ndim != 5:

            raise ValueError(
                "Expected five-dimensional tensor"
            )

        if model_input.shape[1:] != (
            1, 75, 64, 128
        ):

            raise ValueError(
                "Expected shape (N, 1, 75, 64, 128)"
            )

        if model_input.shape[0] == 0:

            raise ValueError(
                "Empty batch is not supported"
            )

        if model_input.shape[0] > 16:

            raise ValueError(
                "Maximum batch size is 16"
            )

        if model_input.dtype != np.float32:

            raise TypeError(
                "Expected float32 input"
            )

        if not np.isfinite(model_input).all():

            raise ValueError(
                "Input contains NaN or infinity"
            )

        if (
            model_input.min() < -1.0001
            or model_input.max() > 1.0001
        ):

            raise ValueError(
                "Input must be normalized to [-1, 1]"
            )

        return np.ascontiguousarray(model_input)


    def predict(
        self,
        context,
        model_input,
        params=None
    ):

        import time
        import torch
        import pandas as pd

        inputs = self.validate_input(model_input)

        records = []

        with self.lock:

            with torch.inference_mode():

                for index in range(len(inputs)):

                    tensor = torch.from_numpy(
                        inputs[index:index + 1]
                    ).to(self.device)

                    start = time.perf_counter()

                    outputs = self.model(tensor)

                    forward_ms = (
                        time.perf_counter() - start
                    ) * 1000

                    if not torch.isfinite(
                        outputs["ctc_logits"]
                    ).all():

                        raise RuntimeError(
                            "Non-finite CTC output"
                        )

                    if not all(
                        torch.isfinite(logits).all()
                        for logits in outputs[
                            "position_logits"
                        ]
                    ):

                        raise RuntimeError(
                            "Non-finite position output"
                        )

                    decode_start = time.perf_counter()

                    scored = (
                        self.hybrid_decoder.score_batch(
                            outputs["ctc_logits"],
                            outputs["position_logits"]
                        )
                    )

                    transcript = (
                        self.hybrid_decoder.select_candidate(
                            scored[0],
                            beta=self.beta
                        )
                    )

                    transcript = " ".join(
                        transcript.lower().split()
                    )

                    greedy_prediction = (
                        self.greedy_decoder.decode(
                            outputs["ctc_logits"]
                        )[0]
                    )

                    decoding_ms = (
                        time.perf_counter() - decode_start
                    ) * 1000

                    records.append({

                        "sample_index": int(index),

                        "transcript": transcript,

                        "greedy_prediction":
                            greedy_prediction,

                        "grammar_prediction":
                            scored[0]["grammar_prediction"],

                        "position_prediction":
                            scored[0]["position_prediction"],

                        "grammar_valid":
                            bool(
                                self.is_valid_sentence(
                                    transcript
                                )
                            ),

                        "word_count":
                            len(transcript.split()),

                        "model_version":
                            self.model_version,

                        "checkpoint_epoch":
                            int(self.checkpoint_epoch),

                        "forward_ms":
                            float(forward_ms),

                        "decoding_ms":
                            float(decoding_ms),

                        "inference_ms":
                            float(
                                forward_ms + decoding_ms
                            )
                    })

        return pd.DataFrame(records)


print("LipSpeakPyFuncModel class created successfully")


# COMMAND ----------

artifacts = {

    "checkpoint": str(checkpoint_path),

    "model_config": str(CONFIG_PATH),

    "model_manifest": str(MANIFEST_PATH),

    "character_tokenizer": str(
        PACKAGE_PATH /
        "models/final/tokenizer.json"
    ),

    "position_tokenizer": str(
        PACKAGE_PATH /
        "models/final/position_tokenizer.json"
    )
}

for name, path in artifacts.items():

    assert Path(path).is_file(), (
        f"Missing artifact: {name}"
    )

    print(name, ":", Path(path).name)

print("\nTotal model artifacts:", len(artifacts))

print("Artifact preparation: PASSED")

# COMMAND ----------

TENSOR_PATH = (
    VALIDATION_PATH / "validation_tensors.npz"
)

VALIDATION_METADATA_PATH = (
    VALIDATION_PATH / "validation_metadata.csv"
)

EXPORT_SUMMARY_PATH = (
    VALIDATION_PATH /
    "validation_export_summary.json"
)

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

print("Validation tensors:",
      validation_tensors.shape)

print("Input example:", input_example.shape)

print("Data type:", input_example.dtype)

print("Reference transcript:",
      validation_metadata.iloc[0]["actual"])

print("\nInput example preparation: PASSED")

# COMMAND ----------

from types import SimpleNamespace

test_context = SimpleNamespace(
    artifacts=artifacts
)

python_model = LipSpeakPyFuncModel()

python_model.load_context(
    test_context
)

sample_prediction = python_model.predict(
    context=test_context,
    model_input=input_example
)

display(sample_prediction)

expected_prediction = (
    validation_metadata.iloc[0][
        "local_prediction"
    ]
)

actual_prediction = (
    sample_prediction.iloc[0]["transcript"]
)

assert actual_prediction == expected_prediction

assert bool(
    sample_prediction.iloc[0]["grammar_valid"]
)

assert sample_prediction.iloc[0]["word_count"] == 6

print("Expected:", expected_prediction)
print("Predicted:", actual_prediction)

print("\nPythonModel inference test: PASSED")

# COMMAND ----------

from mlflow.models import infer_signature

signature = infer_signature(
    input_example,
    sample_prediction
)

print("=" * 60)
print("MLFLOW MODEL SIGNATURE")
print("=" * 60)

print(signature)

print("\nModel signature creation: PASSED")

# COMMAND ----------

import importlib
import mlflow
import torch

from importlib.metadata import (
    version,
    PackageNotFoundError
)

dependency_names = [
    "torch",
    "numpy",
    "pandas",
    "mlflow",
    "jiwer",
    "cloudpickle"
]


def get_package_version(package_name):

    try:

        return version(package_name)

    except PackageNotFoundError:

        module = importlib.import_module(
            package_name
        )

        module_version = getattr(
            module,
            "__version__",
            None
        )

        if module_version is not None:

            return str(module_version)

        if package_name == "mlflow":

            try:

                return version("mlflow-skinny")

            except PackageNotFoundError:

                pass

        raise RuntimeError(
            f"Unable to determine version: {package_name}"
        )


pip_requirements = []

dependency_versions = {}

for name in dependency_names:

    installed_version = get_package_version(name)

    dependency_versions[name] = installed_version

    pip_requirements.append(
        f"{name}=={installed_version}"
    )


# Include PyTorch CPU wheel index if required.

if "+cpu" in dependency_versions["torch"]:

    pip_requirements.insert(
        0,
        "--extra-index-url "
        "https://download.pytorch.org/whl/cpu"
    )


print("=" * 60)
print("LIPSPEAK AI - MODEL DEPENDENCIES")
print("=" * 60)

for name, installed_version in dependency_versions.items():

    print(f"{name}: {installed_version}")

print("\nMLflow requirements:")

for requirement in pip_requirements:

    print(requirement)

print("\nTotal dependencies:", len(dependency_names))

print("\nDependency preparation: PASSED")

# COMMAND ----------

import inspect

RUN_NAME = "LipSpeakNetV3-PyFunc-Packaging"

code_paths = [
    str(PACKAGE_PATH / "lipspeak")
]

assert Path(code_paths[0]).is_dir()

packaging_model = LipSpeakPyFuncModel()

with mlflow.start_run(
    experiment_id=EXPERIMENT_ID,
    run_name=RUN_NAME
) as run:

    PACKAGING_RUN_ID = run.info.run_id

    mlflow.set_tags({

        "project": "LipSpeak AI",

        "model_version": "3.0.0",

        "stage": "pyfunc_packaging",

        "source_validation_run_id":
            PARENT_RUN_ID,

        "model_frozen": "true",

        "framework": "PyTorch",

        "deployment_device": "CPU",

        "input_type": "normalized_video_tensor"
    })

    mlflow.log_params({

        "checkpoint_epoch":
            config["checkpoint_epoch"],

        "checkpoint_sha256":
            actual_hash,

        "beam_width":
            config["decoder"]["beam_width"],

        "candidate_count":
            config["decoder"]["candidate_count"],

        "decoder_beta":
            config["decoder"]["beta"],

        "maximum_batch_size": 16,

        "input_frames": 75,

        "input_height": 64,

        "input_width": 128
    })

    model_kwargs = {

        "python_model": packaging_model,

        "artifacts": artifacts,

        "code_paths": code_paths,

        "signature": signature,

        "input_example": input_example,

        "pip_requirements": pip_requirements
    }

    log_model_parameters = inspect.signature(
        mlflow.pyfunc.log_model
    ).parameters

    if "name" in log_model_parameters:

        model_kwargs["name"] = "lipspeak_pyfunc"

    else:

        model_kwargs["artifact_path"] = (
            "lipspeak_pyfunc"
        )

    model_info = mlflow.pyfunc.log_model(
        **model_kwargs
    )

    MODEL_URI = model_info.model_uri

    print("=" * 60)
    print("PYFUNC MODEL PACKAGING")
    print("=" * 60)

    print("Packaging run ID:", PACKAGING_RUN_ID)

    print("Model URI:", MODEL_URI)

    print("\nMLflow model logging: PASSED")

# COMMAND ----------

loaded_model = mlflow.pyfunc.load_model(
    MODEL_URI
)

print("Model loaded from:", MODEL_URI)

print("\nMLflow model loading: PASSED")

loaded_predictions = loaded_model.predict(
    input_example
)

display(loaded_predictions)

assert loaded_predictions.iloc[0][
    "transcript"
] == expected_prediction

print("\nReloaded model inference: PASSED")

# COMMAND ----------

from lipspeak.decoder import calculate_metrics

pyfunc_predictions = loaded_model.predict(
    validation_tensors
)

assert len(pyfunc_predictions) == 10

comparison = validation_metadata[[

    "sample_index",

    "video_id",

    "actual",

    "local_prediction"

]].merge(

    pyfunc_predictions,

    on="sample_index",

    validate="one_to_one"
)

comparison["prediction_match"] = (
    comparison["local_prediction"]
    == comparison["transcript"]
)

comparison["sentence_correct"] = (
    comparison["actual"]
    == comparison["transcript"]
)

pyfunc_metrics = calculate_metrics(
    comparison["actual"].tolist(),
    comparison["transcript"].tolist()
)

matching_predictions = int(
    comparison["prediction_match"].sum()
)

agreement = float(
    comparison["prediction_match"].mean()
)

pyfunc_summary = {

    "model_version": "3.0.0",

    "model_uri": MODEL_URI,

    "packaging_run_id": PACKAGING_RUN_ID,

    "samples": len(comparison),

    "matching_predictions":
        matching_predictions,

    "different_predictions":
        len(comparison) - matching_predictions,

    "prediction_agreement": agreement,

    "wer": float(pyfunc_metrics["wer"]),

    "cer": float(pyfunc_metrics["cer"]),

    "sentence_accuracy": float(
        pyfunc_metrics["sentence_accuracy"]
    ),

    "grammar_valid_rate": float(
        comparison["grammar_valid"].mean()
    ),

    "mean_inference_ms": float(
        comparison["inference_ms"].mean()
    ),

    "p95_inference_ms": float(
        comparison["inference_ms"].quantile(0.95)
    ),

    "parity_passed": agreement == 1.0
}

display(comparison)

print(json.dumps(
    pyfunc_summary,
    indent=4
))

assert agreement == 1.0

assert comparison["grammar_valid"].all()

print("\nPackaged model parity: PASSED")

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

        loaded_model.predict(invalid_input)

        passed = False

        message = "Invalid input was accepted"

    except Exception as error:

        passed = True

        message = str(error)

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

recovery_prediction = loaded_model.predict(
    input_example
)

recovery_passed = (
    recovery_prediction.iloc[0]["transcript"]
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

assert reliability_summary["reliability_passed"]

print("\nPyFunc reliability testing: PASSED")

# COMMAND ----------

from datetime import datetime, timezone

OUTPUT_PATH = Path(
    "/Volumes/lipspeak/ml/model_artifacts/"
    "mlops_metadata"
)

REPORT_PATH = Path(
    "/Volumes/lipspeak/bronze/evaluation_reports/"
    "pyfunc_validation"
)

OUTPUT_PATH.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_PATH.mkdir(
    parents=True,
    exist_ok=True
)

comparison.to_csv(
    REPORT_PATH / "pyfunc_predictions.csv",
    index=False
)

reliability_results.to_csv(
    REPORT_PATH / "pyfunc_reliability_tests.csv",
    index=False
)

(
    REPORT_PATH / "pyfunc_summary.json"
).write_text(

    json.dumps(
        pyfunc_summary,
        indent=4,
        allow_nan=False
    )
)

(
    REPORT_PATH / "pyfunc_reliability_summary.json"
).write_text(

    json.dumps(
        reliability_summary,
        indent=4,
        allow_nan=False
    )
)

packaging_metadata = {

    "project": "LipSpeak AI",

    "model_name": "LipSpeakNetV3",

    "model_version": "3.0.0",

    "experiment_id": EXPERIMENT_ID,

    "source_validation_run_id": PARENT_RUN_ID,

    "packaging_run_id": PACKAGING_RUN_ID,

    "model_uri": MODEL_URI,

    "checkpoint_epoch": 7,

    "checkpoint_sha256": actual_hash,

    "model_flavor": "python_function",

    "input_shape": [-1, 1, 75, 64, 128],

    "input_dtype": "float32",

    "maximum_batch_size": 16,

    "prediction_agreement": agreement,

    "validation_samples": len(comparison),

    "reliability_tests_passed":
        reliability_summary["passed_tests"],

    "reliability_tests_total":
        reliability_summary["total_tests"],

    "pyfunc_model_packaged": True,

    "pyfunc_model_verified": True,

    "model_registered": False,

    "model_weights_updated": False,

    "test_dataset_loaded": False,

    "created_at_utc":
        datetime.now(timezone.utc).isoformat()
}

metadata_file = (
    OUTPUT_PATH /
    "pyfunc_packaging_metadata.json"
)

metadata_file.write_text(

    json.dumps(
        packaging_metadata,
        indent=4,
        allow_nan=False
    )
)

print("=" * 60)
print("PYFUNC PACKAGING SUMMARY")
print("=" * 60)

print(json.dumps(
    packaging_metadata,
    indent=4
))

print("\nMetadata saved:", metadata_file)

# COMMAND ----------

from mlflow.tracking import MlflowClient

client = MlflowClient()

client.log_metric(
    PACKAGING_RUN_ID,
    "pyfunc_prediction_agreement",
    agreement
)

client.log_metric(
    PACKAGING_RUN_ID,
    "pyfunc_wer",
    pyfunc_summary["wer"]
)

client.log_metric(
    PACKAGING_RUN_ID,
    "pyfunc_mean_inference_ms",
    pyfunc_summary["mean_inference_ms"]
)

client.log_metric(
    PACKAGING_RUN_ID,
    "reliability_tests_passed",
    reliability_summary["passed_tests"]
)

client.log_artifacts(
    PACKAGING_RUN_ID,
    str(REPORT_PATH),
    artifact_path="pyfunc_validation"
)

client.log_artifact(
    PACKAGING_RUN_ID,
    str(metadata_file),
    artifact_path="metadata"
)

client.set_tag(
    PACKAGING_RUN_ID,
    "pyfunc_verified",
    "true"
)

print("Packaging validation logged successfully")

print("Phase 14.10: COMPLETED")

# COMMAND ----------

