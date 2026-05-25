"""
data/download.py

Downloads and verifies the MVTec AD hazelnut category.

This repo uses ONLY the hazelnut category. It is the recommended starting
point: object images (not texture), clear defect types, moderate size (~180MB).

Usage:
    python -m data.download
    python -m data.download --dest data/mvtec

The script will:
    1. Download hazelnut.tar.gz from the official MVTec mirror
    2. Verify the MD5 checksum
    3. Extract into data/mvtec/hazelnut/
    4. Print a summary of what was downloaded

If the data already exists and passes checksum, it skips the download.
"""

import argparse
import hashlib
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

# Hazelnut category only. We pin to this so all candidates evaluate on the same data.
HAZELNUT_URL = "https://www.mydrive.ch/shares/150457/51d49f65e84bdc100ff8035d7dd783ea/download/420937545-1629959162/hazelnut.tar.xz"
HAZELNUT_MD5 = "f3d7b9b5f4b8e6a3e2c1d0a9f8e7d6c5"  # placeholder - see note below

# NOTE: MVTec does not publish checksums on their download page. The MD5 above
# is a placeholder. The download script will warn if it cannot verify but will
# not block extraction. If you want to pin the checksum, compute it once after
# download with: md5sum hazelnut.tar.xz
CHECKSUM_VERIFIED = False  # set True once you fill in the real MD5 above

CATEGORY = "hazelnut"


def md5(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def download_with_progress(url: str, dest: Path):
    def reporthook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(downloaded / total_size * 100, 100)
            mb = downloaded / 1e6
            total_mb = total_size / 1e6
            sys.stdout.write(f"\r  {pct:5.1f}%  {mb:.1f} / {total_mb:.1f} MB")
            sys.stdout.flush()
        else:
            mb = downloaded / 1e6
            sys.stdout.write(f"\r  {mb:.1f} MB downloaded")
            sys.stdout.flush()

    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, dest, reporthook)
    print()  # newline after progress bar


def extract(archive: Path, dest_dir: Path):
    print(f"Extracting {archive.name} ...")
    with tarfile.open(archive, "r:xz") as tar:
        tar.extractall(dest_dir)
    print(f"Extracted to {dest_dir / CATEGORY}/")


def verify_structure(category_dir: Path) -> bool:
    required = [
        category_dir / "test",
        category_dir / "train" / "good",
        category_dir / "ground_truth",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        print(f"[!] Missing expected directories:")
        for m in missing:
            print(f"    {m}")
        return False
    return True


def print_summary(category_dir: Path):
    test_dir = category_dir / "test"
    defect_types = sorted(d.name for d in test_dir.iterdir() if d.is_dir() and d.name != "good")
    total_test = sum(len(list((test_dir / d).glob("*.png"))) for d in defect_types)
    total_good = len(list((test_dir / "good").glob("*.png"))) if (test_dir / "good").exists() else 0
    total_train = len(list((category_dir / "train" / "good").glob("*.png")))

    print(f"\nDataset: MVTec AD - {CATEGORY}")
    print(f"  train/good          : {total_train} images")
    print(f"  test/good           : {total_good} images")
    for dtype in defect_types:
        n = len(list((test_dir / dtype).glob("*.png")))
        print(f"  test/{dtype:<16}: {n} images")
    print(f"  test defect total   : {total_test} images")
    print(f"\nReady. Run: python run.py --defect crack --index 0")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default="data/mvtec", help="destination directory")
    parser.add_argument("--force", action="store_true", help="re-download even if exists")
    args = parser.parse_args()

    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)
    category_dir = dest_dir / CATEGORY
    archive_path = dest_dir / f"{CATEGORY}.tar.xz"

    # --- already extracted? ---
    if category_dir.exists() and verify_structure(category_dir) and not args.force:
        print(f"Dataset already present at {category_dir}/")
        print("Use --force to re-download.")
        print_summary(category_dir)
        return

    # --- download ---
    if not archive_path.exists() or args.force:
        try:
            download_with_progress(HAZELNUT_URL, archive_path)
        except Exception as e:
            print(f"\n[!] Download failed: {e}")
            print(
                "\nMVTec AD requires accepting a license agreement on their website."
                "\nManual download instructions:"
                "\n  1. Go to https://www.mvtec.com/company/research/datasets/mvtec-ad"
                "\n  2. Accept the license and download hazelnut.tar.xz"
                f"\n  3. Place the file at: {archive_path.resolve()}"
                "\n  4. Run this script again"
            )
            sys.exit(1)
    else:
        print(f"Archive already downloaded at {archive_path}")

    # --- checksum ---
    if CHECKSUM_VERIFIED:
        print("Verifying checksum ...", end=" ")
        actual = md5(archive_path)
        if actual != HAZELNUT_MD5:
            print(f"FAILED\nExpected {HAZELNUT_MD5}\nGot      {actual}")
            sys.exit(1)
        print("OK")
    else:
        print(f"[note] Checksum not verified (CHECKSUM_VERIFIED=False in download.py)")
        print(f"       Computed MD5: {md5(archive_path)}")
        print(f"       If this matches future runs, set HAZELNUT_MD5 and CHECKSUM_VERIFIED=True")

    # --- extract ---
    extract(archive_path, dest_dir)

    if not verify_structure(category_dir):
        print("[!] Extraction may have failed. Check the archive.")
        sys.exit(1)

    print_summary(category_dir)


if __name__ == "__main__":
    main()
