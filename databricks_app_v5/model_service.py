import os
import sys
import json
import shutil
import hashlib
import zipfile
import tempfile
import threading
import logging

from pathlib import Path

import torch

from databricks.sdk import WorkspaceClient


logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


EXPECTED_SHA256 = (
    "1d44d3832997c0a560b39b1e8fde611f"
    "44e14786f7f975b1768b5baa5a3de013"
)

PACKAGE_NAME = "lipspeak_v3_deployment.zip"

DEFAULT_VOLUME = (
    "/Volumes/lipspeak/ml/model_artifacts"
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


def get_volume_path():

    volume = os.getenv(
        "MODEL_ARTIFACT_VOLUME",
        DEFAULT_VOLUME
    ).strip()

    if volume.startswith("/Volumes/"):

        return volume.rstrip("/")

    parts = volume.split(".")

    if len(parts) == 3:

        return "/Volumes/" + "/".join(parts)

    raise ValueError(
        f"Invalid volume configuration: {volume}"
    )


class LipSpeakAppService:

    def __init__(self):

        self.lock = threading.RLock()

        self.predictor = None

        self.original_cwd = Path.cwd()

        self.runtime = tempfile.TemporaryDirectory(
            prefix="lipspeak_runtime_"
        )

        self.runtime_path = Path(
            self.runtime.name
        )

        try:

            self.initialize()

        except Exception:

            self.close()

            raise

    def initialize(self):

        torch.set_num_threads(2)

        workspace = WorkspaceClient()

        remote_path = (
            f"{get_volume_path()}/{PACKAGE_NAME}"
        )

        local_zip = (
            self.runtime_path / PACKAGE_NAME
        )

        logger.info(
            "Downloading deployment package"
        )

        response = workspace.files.download(
            remote_path
        )

        if response.contents is None:

            raise RuntimeError(
                "Empty package download"
            )

        try:

            with local_zip.open("wb") as file:

                shutil.copyfileobj(
                    response.contents,
                    file
                )

        finally:

            response.contents.close()

        extract_dir = (
            self.runtime_path / "extracted"
        )

        extract_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        with zipfile.ZipFile(local_zip) as archive:

            total_size = sum(
                member.file_size
                for member in archive.infolist()
            )

            if total_size > 250 * 1024 * 1024:

                raise RuntimeError(
                    "Deployment package too large"
                )

            for member in archive.infolist():

                target = (
                    extract_dir / member.filename
                ).resolve()

                if not target.is_relative_to(
                    extract_dir.resolve()
                ):

                    raise RuntimeError(
                        "Unsafe archive path"
                    )

            archive.extractall(extract_dir)

        configs = list(

            extract_dir.rglob(
                "configs/final/model_config.json"
            )
        )

        if len(configs) != 1:

            raise RuntimeError(
                "Model configuration not found "
                "or multiple configurations found"
            )

        self.package_root = configs[0].parents[2]

        checkpoint = (

            self.package_root

            / "models/final/lipspeak_v3_final.pt"
        )

        if not checkpoint.is_file():

            raise FileNotFoundError(
                "Frozen checkpoint not found"
            )

        if calculate_sha256(
            checkpoint
        ) != EXPECTED_SHA256:

            raise RuntimeError(
                "Model checksum verification failed"
            )

        logger.info(
            "Frozen checkpoint verified"
        )

        sys.path.insert(
            0,
            str(self.package_root)
        )

        # Existing production predictor requires
        # the project root as working directory.

        os.chdir(self.package_root)

        from production.predictor import (
            LipSpeakPredictor
        )

        self.predictor = LipSpeakPredictor(
            device="cpu"
        )

        with configs[0].open() as file:

            self.config = json.load(file)

        logger.info(
            "LipSpeak V3 model ready"
        )

    def get_model_info(self):

        return {

            "model_name":
                self.config["model_name"],

            "model_version":
                self.config["model_version"],

            "checkpoint_epoch":
                self.config["checkpoint_epoch"],

            "device": "CPU",

            "parameters": 1460399,

            "checkpoint_verified": True,

            "decoder":
                self.config["decoder"],

            "validation_metrics":
                self.config["validation_metrics"]
        }

    def predict(self, video_bytes, filename):

        allowed_extensions = {

            ".mp4",
            ".mpg",
            ".mpeg",
            ".avi",
            ".mov",
            ".m4v"
        }

        extension = Path(
            filename
        ).suffix.lower()

        if extension not in allowed_extensions:

            raise ValueError(
                "Unsupported video format"
            )

        if not video_bytes:

            raise ValueError(
                "Uploaded video is empty"
            )

        if len(video_bytes) > 50 * 1024 * 1024:

            raise ValueError(
                "Maximum video size is 50 MB"
            )

        with self.lock:

            if self.predictor is None:

                raise RuntimeError(
                    "Model not initialized"
                )

            with tempfile.TemporaryDirectory(
                prefix="lipspeak_upload_"
            ) as folder:

                video_path = (

                    Path(folder)

                    / f"input{extension}"
                )

                video_path.write_bytes(
                    video_bytes
                )

                result = self.predictor.predict(
                    str(video_path)
                )

                result["video"]["filename"] = (
                    Path(filename).name
                )

                return result

    def close(self):

        with self.lock:

            try:

                if self.predictor is not None:

                    self.predictor.close()

                    self.predictor = None

            finally:

                os.chdir(self.original_cwd)

                if hasattr(self, "package_root"):

                    package_path = str(
                        self.package_root
                    )

                    if package_path in sys.path:

                        sys.path.remove(
                            package_path
                        )

                self.runtime.cleanup()