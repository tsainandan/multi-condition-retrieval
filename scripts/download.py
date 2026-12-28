"""Fetch QUEST's documents and development queries, and check every file's hash.

The test queries are only downloaded with --final, for finished methods.
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

from mcr.data import sha256_of

SOURCE = "https://storage.googleapis.com/gresearch/quest/"
FOLDER = Path("data/quest")
FILES = {
    "documents.jsonl": "1f96b620b165aa49d82ab05715ba6c8ec8d3631e3c04bcfaee3f41872f9ca623",
    "train.jsonl": "45143cc66b378426eef60f7f22765f4d21c10cd9ccd13f6adac6447f06fdbdca",
    "val.jsonl": "7d23798af2d85460941743b1c4ab35a2edeafa7bb3e92479398e8d5f88a44da1",
    # The training queries again, and 5,000 extra ones with a single condition (PLAN-9.md).
    "train_aug.jsonl": "2b150150dcdc16bfde16e7d469d172e7b58c450f9385dcd43a22fce8316ebf46",
}
TEST_FILE = {"test.jsonl": "bde8a4f02bcf74d181af7e0659509f70517f9cc6922c014fbaf186f2a498d318"}


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    files = FILES | (TEST_FILE if "--final" in sys.argv else {})
    for name, expected in files.items():
        path = FOLDER / name
        if not path.exists():
            remote = "documents.zip" if name == "documents.jsonl" else name
            print(f"downloading {remote}", flush=True)
            urllib.request.urlretrieve(SOURCE + remote, FOLDER / remote)
            if remote.endswith(".zip"):
                with zipfile.ZipFile(FOLDER / remote) as archive:
                    member = next(m for m in archive.namelist() if m.endswith("documents.jsonl"))
                    path.write_bytes(archive.read(member))
        found = sha256_of(path)
        if found != expected:
            raise SystemExit(f"{path} has the wrong hash: {found}")
        print(f"{path}: hash is correct")


if __name__ == "__main__":
    main()
