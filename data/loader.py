"""
data/loader.py

Loader for MVTec AD dataset.

Download: https://www.mvtec.com/company/research/datasets/mvtec-ad
Unzip one or more categories into data/mvtec/<category>/

Expected structure:
    data/mvtec/<category>/
        train/good/
        test/
            good/
            <defect_type>/
                ...
        ground_truth/
            <defect_type>/
                <image_name>_mask.png
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image


@dataclass
class Sample:
    image_path: str
    mask_path: Optional[str]     # None for "good" (no defect) images
    category: str
    defect_type: str             # "good" or e.g. "crack", "cut", "hole"
    has_defect: bool

    def load_image(self) -> np.ndarray:
        return np.array(Image.open(self.image_path).convert("RGB"))

    def load_mask(self) -> Optional[np.ndarray]:
        """Returns binary mask (0/1) or None if no defect."""
        if self.mask_path is None:
            return None
        mask = np.array(Image.open(self.mask_path).convert("L"))
        return (mask > 0).astype(np.uint8)

    def ground_truth_bbox(self) -> Optional[Tuple[int, int, int, int]]:
        """
        Returns tight bounding box (x, y, w, h) around the defect mask.
        Returns None if no defect.
        """
        mask = self.load_mask()
        if mask is None or mask.sum() == 0:
            return None
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]
        return (int(x_min), int(y_min), int(x_max - x_min + 1), int(y_max - y_min + 1))


class MVTecLoader:
    """
    Loads samples from a single MVTec AD category.

    Args:
        data_root: path to the category folder, e.g. "data/mvtec/hazelnut"
        split: "train" or "test"
        defect_types: list of defect types to include, e.g. ["crack", "cut"]
                      if None, all defect types in the split are included
                      use ["good"] to get defect-free images only
    """

    def __init__(
        self,
        data_root: str,
        split: str = "test",
        defect_types: Optional[List[str]] = None,
    ):
        self.data_root = Path(data_root)
        self.split = split
        self.category = self.data_root.name
        self._samples = self._scan(defect_types)

    def _scan(self, defect_types: Optional[List[str]]) -> List[Sample]:
        split_dir = self.data_root / self.split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Split directory not found: {split_dir}\n"
                f"Did you download and unzip MVTec AD into {self.data_root}?"
            )

        available = [d.name for d in split_dir.iterdir() if d.is_dir()]
        if defect_types is not None:
            types_to_load = [t for t in defect_types if t in available]
            missing = [t for t in defect_types if t not in available]
            if missing:
                print(f"[MVTecLoader] Warning: defect types not found: {missing}")
                print(f"[MVTecLoader] Available: {available}")
        else:
            types_to_load = available

        samples = []
        for dtype in types_to_load:
            type_dir = split_dir / dtype
            for img_path in sorted(type_dir.glob("*.png")):
                has_defect = dtype != "good"
                mask_path = None
                if has_defect:
                    mask_candidate = (
                        self.data_root / "ground_truth" / dtype /
                        (img_path.stem + "_mask.png")
                    )
                    if mask_candidate.exists():
                        mask_path = str(mask_candidate)
                samples.append(Sample(
                    image_path=str(img_path),
                    mask_path=mask_path,
                    category=self.category,
                    defect_type=dtype,
                    has_defect=has_defect,
                ))
        return samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Sample:
        return self._samples[idx]

    def __iter__(self):
        return iter(self._samples)

    def defect_only(self) -> List[Sample]:
        return [s for s in self._samples if s.has_defect]

    def summary(self):
        from collections import Counter
        counts = Counter(s.defect_type for s in self._samples)
        print(f"Category : {self.category}")
        print(f"Split    : {self.split}")
        print(f"Total    : {len(self._samples)}")
        for dtype, count in sorted(counts.items()):
            print(f"  {dtype:<20} {count}")
