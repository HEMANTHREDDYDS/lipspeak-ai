
import argparse
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

BASE_URL = "https://zenodo.org/records/3625687/files"

RAW_DIR = Path("data/raw")
DOWNLOAD_DIR = RAW_DIR / "downloads"


def download_file(filename):
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    destination = DOWNLOAD_DIR / filename
    temporary = destination.with_suffix(".part")

    if destination.exists() and zipfile.is_zipfile(destination):
        print(f"Already downloaded: {filename}")
        return destination

    url = f"{BASE_URL}/{filename}?download=1"

    print(f"Downloading {filename}...")

    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()

        total = int(response.headers.get("content-length", 0))

        with open(temporary, "wb") as file, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=filename
        ) as progress:

            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
                    progress.update(len(chunk))

    if not zipfile.is_zipfile(temporary):
        raise ValueError(f"Invalid ZIP file: {filename}")

    temporary.replace(destination)

    return destination


def extract_file(zip_path):
    print(f"Extracting {zip_path.name}...")

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(RAW_DIR)

    print(f"Extraction completed: {zip_path.name}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--speakers",
        nargs="+",
        type=int,
        default=[1]
    )

    parser.add_argument(
        "--accept-research-terms",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.accept_research_terms:
        parser.error("Please read and accept the GRID research terms.")

    if any(s < 1 or s > 34 or s == 21 for s in args.speakers):
        parser.error("Invalid speaker ID. Speaker 21 has no video.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    files = ["alignments.zip"]

    files.extend(
        f"s{speaker}.zip" for speaker in args.speakers
    )

    for filename in files:
        zip_path = download_file(filename)
        extract_file(zip_path)

    print("\nGRID dataset downloaded successfully!")


if __name__ == "__main__":
    main()
