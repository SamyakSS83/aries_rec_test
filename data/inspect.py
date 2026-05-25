"""
data/inspect.py

Quick visual inspection of the hazelnut dataset.
Prints a sample grid and shows defect type distribution.

Usage:
    python -m data.inspect
    python -m data.inspect --defect crack --n 4
"""

import argparse
import os
from pathlib import Path
from data.loader import MVTecLoader

DATA_ROOT = "data/mvtec/hazelnut"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--defect", default=None, help="filter to one defect type")
    parser.add_argument("--n", type=int, default=3, help="samples to show per defect")
    args = parser.parse_args()

    loader = MVTecLoader(DATA_ROOT, split="test")
    loader.summary()

    print("\nGround-truth bbox sizes (x, y, w, h):")
    defect_types = [args.defect] if args.defect else None
    loader2 = MVTecLoader(DATA_ROOT, split="test", defect_types=defect_types)
    shown = {}
    for sample in loader2.defect_only():
        dtype = sample.defect_type
        if shown.get(dtype, 0) >= args.n:
            continue
        bbox = sample.ground_truth_bbox()
        img = sample.load_image()
        h, w = img.shape[:2]
        print(
            f"  [{dtype:<12}] {Path(sample.image_path).name}  "
            f"image={w}x{h}  bbox={bbox}"
        )
        shown[dtype] = shown.get(dtype, 0) + 1


if __name__ == "__main__":
    main()
