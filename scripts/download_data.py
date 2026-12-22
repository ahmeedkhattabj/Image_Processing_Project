#!/usr/bin/env python
"""Download and extract the public LPBlur archive (about 112 MB).

The data are hosted on Google Drive and linked from the official LPDGAN
repository: https://github.com/haoyGONG/LPDGAN

Usage
-----
python scripts/download_data.py                 # -> data/LPBlur/{blur,sharp}
python scripts/download_data.py --keep-zip      # keep the downloaded zip
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lp_enhance.config import DATASET_DRIVE_URL, DATA_DIR  # noqa: E402


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (lp-enhance-downloader)"})
    with urllib.request.urlopen(request, timeout=120) as response, open(destination, "wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        next_report = 0.10
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total and done / total >= next_report:
                print(f"  downloaded {done / 1e6:6.1f} / {total / 1e6:.1f} MB ({100 * done / total:5.1f}%)")
                next_report += 0.10
    print(f"Downloaded {done / 1e6:.1f} MB to {destination}")


def extract(archive: Path, target: Path) -> None:
    """Extract LPBlur.zip and flatten the top-level ``LPBlur/`` folder."""

    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        members = zf.infolist()
        for member in members:
            if member.is_dir():
                continue
            parts = Path(member.filename).parts
            if "blur" in parts:
                relative = Path("blur") / parts[-1]
            elif "sharp" in parts:
                relative = Path("sharp") / parts[-1]
            else:
                continue
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(destination, "wb") as dst:
                shutil.copyfileobj(src, dst)
    n_blur = sum(1 for _ in (target / "blur").glob("*.jpg"))
    n_sharp = sum(1 for _ in (target / "sharp").glob("*.jpg"))
    print(f"Extracted {n_blur} blur and {n_sharp} sharp images to {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "LPBlur")
    parser.add_argument("--zip-path", type=Path, default=None)
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args()

    zip_path = args.zip_path or (args.out_dir.parent / "LPBlur.zip")
    if not zip_path.is_file() or zip_path.stat().st_size < 100_000_000:
        print("Downloading LPBlur.zip from the official Google Drive link ...")
        download(DATASET_DRIVE_URL, zip_path)

    print("Extracting archive ...")
    extract(zip_path, args.out_dir)

    if not args.keep_zip and not args.zip_path:
        zip_path.unlink(missing_ok=True)
        print(f"Removed intermediate archive {zip_path}")

    print("Done. Next: python scripts/select_subset.py --full-dir", args.out_dir)


if __name__ == "__main__":
    main()
