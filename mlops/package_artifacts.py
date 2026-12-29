
import hashlib
import json
import platform
import shutil
import zipfile

from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "artifacts/databricks_upload"

PACKAGE_DIR = OUTPUT_DIR / "lipspeak_v3"

ARCHIVE_PATH = OUTPUT_DIR / "lipspeak_v3_deployment.zip"


def sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(data, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def copy_file(relative_path):

    source = ROOT / relative_path

    destination = PACKAGE_DIR / relative_path

    if not source.is_file():

        raise FileNotFoundError(source)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(source, destination)

    print("Copied:", relative_path)


def copy_source(directory):

    source = ROOT / directory

    for path in sorted(source.rglob("*.py")):

        if "__pycache__" in path.parts:

            continue

        copy_file(path.relative_to(ROOT))


def get_dependencies():

    packages = [
        "torch",
        "numpy",
        "pandas",
        "opencv-python",
        "mediapipe",
        "mlflow",
        "jiwer",
        "matplotlib",
        "tqdm",
        "scipy",
        "pyarrow",
        "cloudpickle",
        "protobuf"
    ]

    dependencies = {}

    for package in packages:

        try:

            dependencies[package] = version(package)

        except PackageNotFoundError:

            dependencies[package] = None

    return dependencies


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if PACKAGE_DIR.exists():

        raise RuntimeError(
            "Package directory already exists. "
            "Rename it before creating a new package."
        )

    PACKAGE_DIR.mkdir()

    manifest = read_json(
        ROOT / "models/final/model_manifest.json"
    )

    config = read_json(
        ROOT / "configs/final/model_config.json"
    )

    checkpoint = ROOT / config["checkpoint_path"]

    if sha256(checkpoint) != manifest["sha256"]:

        raise RuntimeError(
            "Checkpoint integrity verification failed."
        )

    if not manifest["model_frozen"]:

        raise RuntimeError(
            "Model is not frozen."
        )

    required_files = [

        "models/final/lipspeak_v3_final.pt",

        "models/final/model_manifest.json",

        "models/final/tokenizer.json",

        "models/final/position_tokenizer.json",

        "models/pretrained/face_landmarker.task",

        "configs/final/model_config.json",

        "reports/final/test/test_summary.json",

        "reports/final/error_analysis/"
        "error_analysis_summary.json",

        "reports/final/ablation/"
        "ablation_summary.json",

        "reports/final/attention/"
        "attention_summary.json",

        "reports/production/"
        "preprocessing_parity.json",

        "reports/production/"
        "reliability_summary.json",

        "reports/production/benchmarks/"
        "device_comparison_n100/"
        "comparison_summary.json",

        "reports/production/benchmarks/"
        "mps_n100/benchmark_summary.json",

        "reports/production/benchmarks/"
        "cpu_n100/benchmark_summary.json"
    ]

    for path in required_files:

        copy_file(path)

    copy_source("lipspeak")

    copy_source("production")

    dependencies = get_dependencies()

    save_json(
        dependencies,
        PACKAGE_DIR / "dependency_versions.json"
    )

    requirements = [

        f"{name}=={package_version}"

        for name, package_version
        in dependencies.items()

        if package_version is not None
    ]

    (
        PACKAGE_DIR / "requirements-local.txt"
    ).write_text(
        "\n".join(requirements) + "\n",
        encoding="utf-8"
    )

    test_summary = read_json(
        ROOT / "reports/final/test/test_summary.json"
    )

    benchmark = read_json(
        ROOT /
        "reports/production/benchmarks/"
        "device_comparison_n100/"
        "comparison_summary.json"
    )

    package_metadata = {

        "project": "LipSpeak AI",

        "model_version": config["model_version"],

        "checkpoint_epoch": config["checkpoint_epoch"],

        "checkpoint_sha256": manifest["sha256"],

        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "python_version": platform.python_version(),

        "source_platform": platform.platform(),

        "source_architecture": platform.machine(),

        "model_parameters": 1460399,

        "test_metrics": test_summary["test_metrics"],

        "test_word_accuracy":
            test_summary["word_accuracy"],

        "device_prediction_agreement":
            benchmark["prediction_agreement"],

        "production_mps_mean_latency_ms":
            benchmark["paired_mps_mean_latency_ms"],

        "production_cpu_mean_latency_ms":
            benchmark["paired_cpu_mean_latency_ms"],

        "raw_dataset_included": False,

        "training_required": False,

        "model_weights_updated": False
    }

    save_json(
        package_metadata,
        PACKAGE_DIR / "package_metadata.json"
    )

    inventory = []

    for path in sorted(PACKAGE_DIR.rglob("*")):

        if path.is_file():

            inventory.append({

                "path": str(
                    path.relative_to(PACKAGE_DIR)
                ),

                "size_bytes": path.stat().st_size,

                "sha256": sha256(path)
            })

    save_json(
        inventory,
        PACKAGE_DIR / "file_inventory.json"
    )

    with zipfile.ZipFile(
        ARCHIVE_PATH,
        mode="w",
        compression=zipfile.ZIP_DEFLATED
    ) as archive:

        for path in sorted(
            PACKAGE_DIR.rglob("*")
        ):

            if path.is_file():

                archive.write(

                    path,

                    arcname=str(
                        path.relative_to(PACKAGE_DIR)
                    )
                )

    with zipfile.ZipFile(
        ARCHIVE_PATH,
        mode="r"
    ) as archive:

        if archive.testzip() is not None:

            raise RuntimeError(
                "ZIP integrity verification failed."
            )

    summary = {

        "archive": str(
            ARCHIVE_PATH.relative_to(ROOT)
        ),

        "archive_size_mb":
            ARCHIVE_PATH.stat().st_size / (1024 ** 2),

        "archive_sha256": sha256(ARCHIVE_PATH),

        "packaged_files": len(inventory) + 1,

        "checkpoint_integrity_verified": True,

        "zip_integrity_verified": True,

        "model_weights_updated": False,

        "package_created": True,

        "dependencies": dependencies
    }

    save_json(

        summary,

        ROOT / "reports/mlops/package_summary.json"
    )

    print("\nDEPLOYMENT PACKAGE SUMMARY\n")

    print(
        json.dumps(summary, indent=4)
    )


if __name__ == "__main__":

    main()
