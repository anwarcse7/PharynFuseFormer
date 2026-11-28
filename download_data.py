"""Fetch an explicitly selected version of the dataset cited by the study."""
import argparse
import json
from pathlib import Path

HANDLE = "bebeaa/pharyngitis-images-dataset"


def fetch(version, receipt):
    import kagglehub
    if version < 1:
        raise ValueError("Use the version number from the dataset page")
    location = Path(kagglehub.dataset_download(f"{HANDLE}/versions/{version}")).resolve()
    if not location.is_dir():
        raise ValueError("Download did not return a dataset directory")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("x") as f:
        json.dump({"handle": HANDLE, "version": version, "local_root": str(location)}, f, indent=2)
    print(location)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", type=int, required=True)
    p.add_argument("--receipt", type=Path, default=Path("private/download.json"))
    a = p.parse_args()
    fetch(a.version, a.receipt)
