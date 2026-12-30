# Databricks notebook source
import sys
import platform
import importlib.metadata as metadata

print("Python version:", sys.version)
print("Operating system:", platform.system())
print("Architecture:", platform.machine())

packages = [
    "torch",
    "numpy",
    "pandas",
    "mlflow",
    "pyspark",
    "cv2",
    "mediapipe"
]

for package in packages:

    try:

        module = __import__(package)

        print(
            package,
            getattr(module, "__version__", "Available")
        )

    except Exception as error:

        print(package, "Unavailable:", str(error))

# COMMAND ----------

display(
    spark.sql("SHOW SCHEMAS IN lipspeak")
)

# COMMAND ----------

display(
    dbutils.fs.ls(
        "/Volumes/lipspeak/ml/model_artifacts/"
    )
)

# COMMAND ----------

import zipfile
from pathlib import Path

ARCHIVE_PATH = Path(
    "/Volumes/lipspeak/ml/model_artifacts/"
    "lipspeak_v3_deployment.zip"
)

PACKAGE_PATH = Path(
    "/Volumes/lipspeak/ml/model_artifacts/"
    "lipspeak_v3"
)

if not ARCHIVE_PATH.is_file():

    raise FileNotFoundError(ARCHIVE_PATH)

PACKAGE_PATH.mkdir(
    parents=True,
    exist_ok=True
)

with zipfile.ZipFile(ARCHIVE_PATH) as archive:

    if archive.testzip() is not None:

        raise RuntimeError("Invalid deployment archive")

    # Reject archive entries outside the destination.

    for member in archive.infolist():

        target = (
            PACKAGE_PATH / member.filename
        ).resolve()

        if not target.is_relative_to(
            PACKAGE_PATH.resolve()
        ):

            raise RuntimeError(
                f"Unsafe archive entry: {member.filename}"
            )

    archive.extractall(PACKAGE_PATH)

print("Package extracted successfully")

print("Package location:", PACKAGE_PATH)

# COMMAND ----------

import hashlib
import json

def sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


inventory = json.loads(

    (
        PACKAGE_PATH / "file_inventory.json"
    ).read_text()
)

failures = []

for item in inventory:

    path = PACKAGE_PATH / item["path"]

    if not path.is_file():

        failures.append({
            "path": item["path"],
            "error": "Missing file"
        })

        continue

    if sha256(path) != item["sha256"]:

        failures.append({
            "path": item["path"],
            "error": "SHA-256 mismatch"
        })

assert not failures, failures

print("Verified files:", len(inventory))
print("Failed files:", len(failures))
print("Artifact integrity: PASSED")

# COMMAND ----------

model_config = json.loads(

    (
        PACKAGE_PATH /
        "configs/final/model_config.json"
    ).read_text()
)

model_manifest = json.loads(

    (
        PACKAGE_PATH /
        "models/final/model_manifest.json"
    ).read_text()
)

checkpoint_path = (
    PACKAGE_PATH /
    model_config["checkpoint_path"]
)

assert sha256(checkpoint_path) == model_manifest["sha256"]

assert model_manifest["model_frozen"]

print("Model:", model_config["model_name"])
print("Version:", model_config["model_version"])
print("Epoch:", model_config["checkpoint_epoch"])
print("Decoder:", model_config["decoder"])
print("Checkpoint integrity: PASSED")

# COMMAND ----------

package_metadata = json.loads(

    (
        PACKAGE_PATH /
        "package_metadata.json"
    ).read_text()
)

print(
    json.dumps(
        package_metadata,
        indent=4
    )
)

# COMMAND ----------

import mlflow

mlflow.set_tracking_uri("databricks")

mlflow.set_registry_uri("databricks-uc")

print("MLflow version:", mlflow.__version__)
print("Tracking URI:", mlflow.get_tracking_uri())
print("Registry URI:", mlflow.get_registry_uri())