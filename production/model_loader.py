
import hashlib

import torch

from lipspeak.model_v3 import LipSpeakNetV3

from production.config import (
    PROJECT_ROOT,
    load_model_config,
    load_model_manifest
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


def select_device(requested="auto"):

    if requested == "auto":

        if torch.cuda.is_available():

            return torch.device("cuda")

        if torch.backends.mps.is_available():

            return torch.device("mps")

        return torch.device("cpu")

    if requested == "cuda":

        if not torch.cuda.is_available():

            raise RuntimeError("CUDA is unavailable.")

    elif requested == "mps":

        if not torch.backends.mps.is_available():

            raise RuntimeError("MPS is unavailable.")

    elif requested != "cpu":

        raise ValueError(
            f"Unsupported device: {requested}"
        )

    return torch.device(requested)


def synchronize(device):

    if device.type == "mps":

        torch.mps.synchronize()

    elif device.type == "cuda":

        torch.cuda.synchronize(device)


def load_frozen_model(requested_device="auto"):

    config = load_model_config()

    manifest = load_model_manifest()

    if not manifest["model_frozen"]:

        raise RuntimeError("Model is not frozen.")

    checkpoint_path = (
        PROJECT_ROOT / config["checkpoint_path"]
    )

    if not checkpoint_path.is_file():

        raise FileNotFoundError(checkpoint_path)

    actual_hash = calculate_sha256(checkpoint_path)

    if actual_hash != manifest["sha256"]:

        raise RuntimeError(
            "Checkpoint SHA-256 verification failed."
        )

    if config["decoder"] != manifest["decoder"]:

        raise RuntimeError(
            "Frozen decoder configuration mismatch."
        )

    checkpoint = torch.load(

        checkpoint_path,

        map_location="cpu",

        weights_only=True
    )

    if checkpoint["epoch"] != config["checkpoint_epoch"]:

        raise RuntimeError(
            "Checkpoint epoch mismatch."
        )

    if checkpoint["model_config"] != config["architecture"]:

        raise RuntimeError(
            "Model architecture mismatch."
        )

    device = select_device(requested_device)

    model = LipSpeakNetV3(
        **checkpoint["model_config"]
    )

    model.load_state_dict(

        checkpoint["model_state_dict"],

        strict=True
    )

    model.requires_grad_(False)

    model.eval()

    model.to(device)

    parameter_count = sum(

        parameter.numel()

        for parameter in model.parameters()
    )

    if parameter_count != 1460399:

        raise RuntimeError(
            f"Unexpected parameter count: {parameter_count}"
        )

    information = {

        "model_name": config["model_name"],

        "model_version": config["model_version"],

        "checkpoint_epoch": checkpoint["epoch"],

        "parameters": parameter_count,

        "device": str(device),

        "checkpoint_sha256": actual_hash,

        "checkpoint_verified": True,

        "decoder": config["decoder"]
    }

    return model, device, config, information
