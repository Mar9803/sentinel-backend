"""Scarica data/creditcard.csv dalla release, se il file non è già sul disco.

Il CSV non sta in git. Render lo cancella a ogni deploy, quindi il build
lo riprende dall'allegato pubblico della release.
"""

from __future__ import annotations

import gzip
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "creditcard.csv"
ARCHIVE = ROOT / "data" / "creditcard.csv.gz"
URL = (
    "https://github.com/Mar9803/sentinel-backend/releases/download/"
    "card-file-2013/creditcard.csv.gz"
)
MIN_BYTES = 100_000_000


def main() -> int:
    if DEST.exists() and DEST.stat().st_size >= MIN_BYTES:
        print(f"Card file already present: {DEST}")
        return 0

    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, ARCHIVE)
    with gzip.open(ARCHIVE, "rb") as src, DEST.open("wb") as out:
        shutil.copyfileobj(src, out)
    ARCHIVE.unlink(missing_ok=True)

    size = DEST.stat().st_size
    if size < MIN_BYTES:
        DEST.unlink(missing_ok=True)
        print(f"Card file is too small after download: {size} bytes", file=sys.stderr)
        return 1
    print(f"Card file ready: {DEST} ({size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
