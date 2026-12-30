import os
import sys
import subprocess
import importlib.metadata
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent

PYTHON = sys.executable

OPENCV_PACKAGES = [
    "opencv-python",
    "opencv-python-headless",
    "opencv-contrib-python",
    "opencv-contrib-python-headless",
]


def log(message):

    print(
        f"[LIPSPEAK V5] {message}",
        flush=True
    )


def run_command(arguments):

    log("Running: " + " ".join(arguments))

    subprocess.run(
        arguments,
        check=True,
        cwd=str(APP_DIR)
    )


def installed_version(package):

    try:

        return importlib.metadata.version(package)

    except importlib.metadata.PackageNotFoundError:

        return None


def configure_opencv():

    log("Checking OpenCV packages")

    installed = {
        package: installed_version(package)
        for package in OPENCV_PACKAGES
    }

    for package, version in installed.items():

        log(f"{package}: {version}")

    headless_ready = (
        installed["opencv-contrib-python-headless"]
        == "4.11.0.86"
        and all(
            installed[package] is None
            for package in OPENCV_PACKAGES
            if package != "opencv-contrib-python-headless"
        )
    )

    if not headless_ready:

        log("Removing conflicting OpenCV packages")

        run_command([
            PYTHON,
            "-m",
            "pip",
            "uninstall",
            "-y",
            *OPENCV_PACKAGES
        ])

        log("Installing headless OpenCV")

        run_command([
            PYTHON,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-cache-dir",
            "opencv-contrib-python-headless==4.11.0.86"
        ])

    else:

        log("Headless OpenCV already configured")


def validate_dependencies():

    log("Testing OpenCV, MediaPipe and PyTorch")

    run_command([
        PYTHON,
        "-c",
        """
import cv2
print("OpenCV:", cv2.__version__, flush=True)

import mediapipe
print("MediaPipe:", mediapipe.__version__, flush=True)

import torch
print("PyTorch:", torch.__version__, flush=True)

import numpy
print("NumPy:", numpy.__version__, flush=True)

print("ALL IMPORTS SUCCESSFUL", flush=True)
"""
    ])


def start_streamlit():

    port = os.environ.get(
        "DATABRICKS_APP_PORT",
        "8000"
    )

    log(f"Starting Streamlit on port {port}")

    os.chdir(APP_DIR)

    arguments = [
        PYTHON,
        "-m",
        "streamlit",
        "run",
        str(APP_DIR / "app.py"),
        "--server.address=0.0.0.0",
        f"--server.port={port}",
        "--server.headless=true",
        "--server.maxUploadSize=50"
    ]

    os.execv(PYTHON, arguments)


def main():

    log("STARTUP VERSION 5")
    log(f"Python executable: {PYTHON}")
    log(f"Python version: {sys.version}")
    log(f"Application directory: {APP_DIR}")

    configure_opencv()

    validate_dependencies()

    start_streamlit()


if __name__ == "__main__":

    main()